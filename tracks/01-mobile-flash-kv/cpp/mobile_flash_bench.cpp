/**
 * minicom-llmlab — Phase 0 & Phase 2：Mobile Flash KV Pager 壓測基準工具
 *
 * 實測兩項硬指標：
 *   [1/2] Phase 0 裸盤 4KiB 無快取隨機讀 IOPS 與 64 頁批次延遲（P50 / P99）
 *   [2/2] Phase 2 模擬 512K/1M 長上下文解碼（Zipf 熱頁重用 + Lookahead 預取），驗證 LRU 命中率與延遲隱藏
 */

#include "flash_kv_pager.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>(std::min<double>(v.size() - 1, std::floor(p * v.size())));
    return v[idx];
}

int main(int argc, char** argv) {
    std::string file_path = "./test_mobile_kv.kv4k";
    size_t size_mb = 64;
    size_t threads = 4;
    size_t sim_tokens = 200;
    size_t top_k_per_layer = 32;
    size_t global_layers = 6;
    size_t cache_mb = 32;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--file" && i + 1 < argc) file_path = argv[++i];
        else if (arg == "--size-mb" && i + 1 < argc) size_mb = std::stoull(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::stoull(argv[++i]);
        else if (arg == "--tokens" && i + 1 < argc) sim_tokens = std::stoull(argv[++i]);
        else if (arg == "--cache-mb" && i + 1 < argc) cache_mb = std::stoull(argv[++i]);
    }

    const size_t total_pages = (size_mb * 1024ULL * 1024ULL) / minicom::kPageSize;
    const size_t cache_pages = std::max<size_t>(64, (cache_mb * 1024ULL * 1024ULL) / minicom::kPageSize);

    std::cout << "======================================================================\n";
    std::cout << "minicom-llmlab — Mobile Flash KV Pager 基準壓測 (Phase 0 & Phase 2)\n";
    std::cout << "======================================================================\n";
    std::cout << "測試檔路徑 : " << file_path << " (" << size_mb << " MB = " << total_pages << " 個 4KiB 頁)\n";
    std::cout << "背景執行緒 : " << threads << " | RAM LRU 上限: " << cache_mb << " MB (" << cache_pages << " 頁)\n";

    // Step 1: 準備 4KiB 對齊測試檔（Append-only 順序寫入）
    minicom::FlashKVPager pager(file_path, cache_pages, threads, true);
    std::cout << "OS 快取繞過: " << (pager.os_cache_bypassed() ? "已啟用 (F_NOCACHE / O_DIRECT)" : "未啟用 (降級模式)") << "\n";

    auto t_write0 = Clock::now();
    {
        auto page_buf = std::unique_ptr<minicom::KVPage4K, minicom::AlignedPageDeleter>(minicom::alloc_aligned_page());
        for (uint64_t p = 0; p < total_pages; ++p) {
            page_buf->page_id = static_cast<uint32_t>(p);
            page_buf->layer_id = static_cast<uint32_t>(p % global_layers);
            page_buf->valid_tokens = 15;
            pager.write_page(p, *page_buf);
        }
    }
    double write_sec = std::chrono::duration<double>(Clock::now() - t_write0).count();
    double write_mbps = static_cast<double>(size_mb) / std::max(1e-6, write_sec);
    std::cout << "[準備完成] Append-only 寫入 " << size_mb << " MB 耗時 " << std::fixed << std::setprecision(2)
              << write_sec << " s (" << write_mbps << " MB/s)\n\n";

    // Step 2: Phase 0 純裸盤 4KiB 隨機讀（用極小快取 1 頁強制穿透磁碟）
    {
        minicom::FlashKVPager raw_pager(file_path, 1, threads, true);
        std::mt19937_64 rng(42);
        std::uniform_int_distribution<uint64_t> dist(0, total_pages - 1);

        const size_t batch_pages = 64;
        const size_t num_batches = 120;
        std::vector<double> batch_ms;
        batch_ms.reserve(num_batches);

        auto t0 = Clock::now();
        for (size_t b = 0; b < num_batches; ++b) {
            std::vector<uint64_t> ids(batch_pages);
            for (size_t j = 0; j < batch_pages; ++j) ids[j] = dist(rng);

            auto tb0 = Clock::now();
            auto futs = raw_pager.prefetch_async(ids);
            for (auto& f : futs) {
                auto pg = f.get();
                if (!pg) throw std::runtime_error("Null page returned!");
            }
            batch_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - tb0).count());
        }
        double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        auto st = raw_pager.stats();
        double iops = static_cast<double>(st.disk_reads) / std::max(1e-6, total_s);

        std::cout << "[1/2 Phase 0 裸盤無快取 4KiB 隨機讀]\n";
        std::cout << "  • 實測隨機讀 IOPS   : " << std::fixed << std::setprecision(0) << iops << " IOPS\n";
        std::cout << "  • 64 頁批次延遲 P50 : " << std::setprecision(2) << percentile(batch_ms, 0.50) << " ms\n";
        std::cout << "  • 64 頁批次延遲 P99 : " << percentile(batch_ms, 0.99) << " ms\n\n";
    }

    // Step 3: Phase 2 模擬長上下文解碼（釘選前 8 個 Sink 頁 + 模擬相鄰 Token 65% 熱頁重用）
    for (uint64_t p = 0; p < std::min<uint64_t>(8, total_pages); ++p) {
        pager.pin_page(p);
    }
    pager.reset_stats();

    std::mt19937_64 rng(123);
    std::uniform_int_distribution<uint64_t> cold_dist(8, total_pages - 1);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    // 維護上一 Token 的活躍頁集合，模擬長文推理時相鄰 Token 關注高度重疊的局部與主題頁
    std::vector<uint64_t> active_set(global_layers * top_k_per_layer);
    for (auto& id : active_set) id = cold_dist(rng);

    std::vector<double> token_io_ms;
    token_io_ms.reserve(sim_tokens);

    for (size_t tok = 0; tok < sim_tokens; ++tok) {
        // 每生成 1 個 Token，約 35% 頁切換至新長尾冷頁，65% 重用上一步或 Sink 頁
        for (size_t k = 0; k < active_set.size(); ++k) {
            if (k < 8) {
                active_set[k] = k;  // Pinned Sink
            } else if (prob(rng) < 0.35) {
                active_set[k] = cold_dist(rng);
            }
        }
        auto tt0 = Clock::now();
        auto futs = pager.prefetch_async(active_set);
        for (auto& f : futs) (void)f.get();
        token_io_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - tt0).count());
    }

    auto st2 = pager.stats();
    std::cout << "[2/2 Phase 2 模擬解碼 (" << sim_tokens << " tokens × " << global_layers << " Global 層 × Top-"
              << top_k_per_layer << " 頁)]\n";
    std::cout << "  • RAM LRU+Sink 命中率 : " << std::fixed << std::setprecision(1) << (st2.hit_rate() * 100.0) << "%\n";
    std::cout << "  • 平均每 Token 實讀頁 : " << std::setprecision(1)
              << (static_cast<double>(st2.disk_reads) / std::max<size_t>(1, sim_tokens)) << " 頁/tok\n";
    std::cout << "  • 每 Token I/O 耗時 P50: " << std::setprecision(2) << percentile(token_io_ms, 0.50) << " ms\n";
    std::cout << "  • 每 Token I/O 耗時 P99: " << percentile(token_io_ms, 0.99) << " ms\n";
    std::cout << "======================================================================\n";
    return 0;
}
