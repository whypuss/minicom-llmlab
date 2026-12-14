#pragma once

/**
 * minicom-llmlab — Mobile Flash KV Pager (C++17, Header-Only)
 *
 * 專為 iOS (Apple NVMe) 與 Android (UFS 4.0) 設計的 4KiB 頁對齊稀疏 KV 儲存與預取引擎：
 *   1. 嚴格 4,096 Bytes 物理頁對齊結構體 KVPage4K（編譯期 static_assert 驗證）。
 *   2. 自動繞過 OS Page Cache：macOS/iOS 啟用 fcntl(F_NOCACHE)，Linux/Android 啟用 O_DIRECT，
 *      徹底避免讀取 1.5–3 GB KV 檔撐爆 Page Cache 觸發 iOS Jetsam / Android LMK 殺 App。
 *   3. 固定上限 RAM LRU Hot Page Cache + Sink 頁永久釘選（Pinned）。
 *   4. 多執行緒 pread() 非同步 Lookahead 預取佇列（零 io_uring 依賴，100% 相容行動端沙盒）。
 */

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace minicom {

constexpr size_t kPageSize = 4096;

// 嚴格 4,096 Bytes 物理頁結構：每頁 15 tokens（256-dim INT4 K + 256-dim INT4 V）+ scales + 摘要 + 元數據
struct alignas(4096) KVPage4K {
    uint8_t  k_int4[15][128];   // 1,920 B
    uint8_t  v_int4[15][128];   // 1,920 B
    uint16_t k_scales[15][2];   //    60 B
    uint16_t v_scales[15][2];   //    60 B
    int8_t   page_summary[64];  //    64 B
    float    summary_scale;     //     4 B
    uint32_t page_id;           //     4 B
    uint32_t layer_id;          //     4 B
    uint32_t token_start;       //     4 B
    uint16_t valid_tokens;      //     2 B
    uint16_t flags;             //     2 B
    uint32_t crc32;             //     4 B
    uint8_t  reserved[48];      //    48 B
};

static_assert(sizeof(KVPage4K) == kPageSize, "KVPage4K must be exactly 4096 bytes!");

inline KVPage4K* alloc_aligned_page() {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPageSize, kPageSize) != 0 || ptr == nullptr) {
        throw std::bad_alloc();
    }
    std::memset(ptr, 0, kPageSize);
    return static_cast<KVPage4K*>(ptr);
}

struct AlignedPageDeleter {
    void operator()(KVPage4K* p) const noexcept { std::free(p); }
};

using PagePtr = std::shared_ptr<KVPage4K>;

struct PagerStats {
    uint64_t total_requests = 0;
    uint64_t cache_hits = 0;
    uint64_t disk_reads = 0;
    double hit_rate() const {
        return total_requests ? (static_cast<double>(cache_hits) / static_cast<double>(total_requests)) : 0.0;
    }
};

class FlashKVPager {
public:
    FlashKVPager(const std::string& file_path, size_t max_cache_pages, size_t io_threads = 4, bool bypass_os_cache = true)
        : max_cache_pages_(max_cache_pages > 0 ? max_cache_pages : 1),
          stop_(false) {
        int flags = O_RDWR | O_CREAT;
#if defined(__linux__) && defined(O_DIRECT)
        if (bypass_os_cache) {
            flags |= O_DIRECT;
        }
#endif
        fd_ = ::open(file_path.c_str(), flags, 0644);
        if (fd_ < 0) {
#if defined(__linux__) && defined(O_DIRECT)
            // 部分檔案系統（如 tmpfs）不支援 O_DIRECT，自動降級並記錄
            if (bypass_os_cache) {
                fd_ = ::open(file_path.c_str(), O_RDWR | O_CREAT, 0644);
                bypass_active_ = false;
            }
#endif
        } else {
            bypass_active_ = bypass_os_cache;
        }
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open KV file: " + file_path);
        }

#if defined(__APPLE__)
        if (bypass_os_cache) {
            if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
                bypass_active_ = true;
            } else {
                bypass_active_ = false;
            }
        }
#endif

        workers_.reserve(io_threads);
        for (size_t i = 0; i < io_threads; ++i) {
            workers_.emplace_back([this]() { this->worker_loop(); });
        }
    }

    ~FlashKVPager() {
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            stop_ = true;
        }
        queue_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    FlashKVPager(const FlashKVPager&) = delete;
    FlashKVPager& operator=(const FlashKVPager&) = delete;

    bool os_cache_bypassed() const noexcept { return bypass_active_; }

    // Append-only 寫入單頁（Chunked Prefill 階段使用）
    void write_page(uint64_t page_index, const KVPage4K& page) {
        off_t offset = static_cast<off_t>(page_index * kPageSize);
        ssize_t n = ::pwrite(fd_, &page, kPageSize, offset);
        if (n != static_cast<ssize_t>(kPageSize)) {
            throw std::runtime_error("pwrite failed for page " + std::to_string(page_index));
        }
    }

    // 永久釘選 Sink / Window 頁，絕不被 LRU 淘汰
    void pin_page(uint64_t page_index) {
        auto page = get_page_sync(page_index);
        std::lock_guard<std::mutex> lk(cache_mu_);
        pinned_[page_index] = std::move(page);
    }

    // 跨層 Lookahead 非同步預取一批頁，回傳可等待的 future 陣列
    std::vector<std::future<PagePtr>> prefetch_async(const std::vector<uint64_t>& page_indices) {
        std::vector<std::future<PagePtr>> futures;
        futures.reserve(page_indices.size());
        for (uint64_t idx : page_indices) {
            std::promise<PagePtr> prom;
            futures.push_back(prom.get_future());

            // 若已命中 Pinned 或 LRU Cache，直接立即完成（零背景排隊）
            if (auto cached = try_get_cached(idx)) {
                prom.set_value(std::move(cached));
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                tasks_.push(Task{idx, std::move(prom)});
            }
            queue_cv_.notify_one();
        }
        return futures;
    }

    // 同步讀取單頁（優先命中 Pinned / LRU，未命中才執行 4KiB 對齊 pread）
    PagePtr get_page_sync(uint64_t page_index) {
        if (auto cached = try_get_cached(page_index)) {
            return cached;
        }
        return read_from_disk_and_cache(page_index);
    }

    PagerStats stats() const {
        PagerStats s;
        s.total_requests = total_requests_.load(std::memory_order_relaxed);
        s.cache_hits = cache_hits_.load(std::memory_order_relaxed);
        s.disk_reads = disk_reads_.load(std::memory_order_relaxed);
        return s;
    }

    void reset_stats() {
        total_requests_.store(0, std::memory_order_relaxed);
        cache_hits_.store(0, std::memory_order_relaxed);
        disk_reads_.store(0, std::memory_order_relaxed);
    }

private:
    struct Task {
        uint64_t page_index;
        std::promise<PagePtr> promise;
    };

    PagePtr try_get_cached(uint64_t page_index) {
        total_requests_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(cache_mu_);
        auto pit = pinned_.find(page_index);
        if (pit != pinned_.end()) {
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return pit->second;
        }
        auto it = cache_map_.find(page_index);
        if (it != cache_map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return it->second->second;
        }
        return nullptr;
    }

    PagePtr read_from_disk_and_cache(uint64_t page_index) {
        PagePtr page(alloc_aligned_page(), AlignedPageDeleter{});
        off_t offset = static_cast<off_t>(page_index * kPageSize);
        ssize_t n = ::pread(fd_, page.get(), kPageSize, offset);
        if (n != static_cast<ssize_t>(kPageSize)) {
            throw std::runtime_error("pread failed at page " + std::to_string(page_index));
        }
        disk_reads_.fetch_add(1, std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(cache_mu_);
        auto it = cache_map_.find(page_index);
        if (it != cache_map_.end()) {
            it->second->second = page;
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            return page;
        }
        lru_list_.emplace_front(page_index, page);
        cache_map_[page_index] = lru_list_.begin();
        if (cache_map_.size() > max_cache_pages_) {
            auto last = lru_list_.back();
            cache_map_.erase(last.first);
            lru_list_.pop_back();
        }
        return page;
    }

    void worker_loop() {
        while (true) {
            Task task;
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [this]() { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            try {
                // 背景取出時再確認一次是否已被同批次其他執行緒載入
                PagePtr p = nullptr;
                {
                    std::lock_guard<std::mutex> lk(cache_mu_);
                    auto it = cache_map_.find(task.page_index);
                    if (it != cache_map_.end()) {
                        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
                        p = it->second->second;
                    }
                }
                if (!p) {
                    p = read_from_disk_and_cache(task.page_index);
                }
                task.promise.set_value(std::move(p));
            } catch (...) {
                task.promise.set_exception(std::current_exception());
            }
        }
    }

    int fd_ = -1;
    bool bypass_active_ = false;
    size_t max_cache_pages_;

    std::mutex cache_mu_;
    std::unordered_map<uint64_t, PagePtr> pinned_;
    std::list<std::pair<uint64_t, PagePtr>> lru_list_;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, PagePtr>>::iterator> cache_map_;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::queue<Task> tasks_;
    bool stop_;
    std::vector<std::thread> workers_;

    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> disk_reads_{0};
};

}  // namespace minicom
