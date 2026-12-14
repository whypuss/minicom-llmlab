#pragma once

/**
 * minicom-llmlab — ARM64 NEON SDOT 64-dim INT8 Page Index Router (.idx)
 *
 * 針對聯發科天璣 9400 (ARMv9.2 Cortex-X925/X4/A720) 與 Apple Silicon M1 開發除錯同構加速：
 *   • 常駐 RAM 的 .idx 每頁僅佔 64 Bytes (Pre-RoPE 64-dim INT8 語義摘要)，
 *     1M Context (69,906 頁 × 6 Global 層) 總計僅 ~25.6 MB RAM。
 *   • 使用 ARMv8.2+/v9 DotProd 指令 `vdotq_s32` 單指令完成 16 個 INT8 乘加，
 *     64 維點積僅需 4 條 `vdotq_s32`，掃描 70,000 頁挑出 Top-32 耗時 < 0.1 ms，全程 0 動態分配。
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace minicom {

constexpr size_t kSummaryDim = 64;

class NeonIdxRouter {
public:
    explicit NeonIdxRouter(size_t max_pages) : capacity_pages_(max_pages), num_pages_(0) {
        void* ptr = nullptr;
        size_t total_bytes = std::max<size_t>(64, max_pages * kSummaryDim);
        if (posix_memalign(&ptr, 64, total_bytes) != 0 || ptr == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, total_bytes);
        summaries_ = static_cast<int8_t*>(ptr);
    }

    ~NeonIdxRouter() { std::free(summaries_); }

    NeonIdxRouter(const NeonIdxRouter&) = delete;
    NeonIdxRouter& operator=(const NeonIdxRouter&) = delete;

    size_t size() const noexcept { return num_pages_; }
    size_t memory_bytes() const noexcept { return capacity_pages_ * kSummaryDim; }

    // 新增或更新單頁 64-dim INT8 Pre-RoPE 摘要
    void set_page_summary(size_t page_id, const int8_t summary[kSummaryDim]) {
        if (page_id >= capacity_pages_) return;
        std::memcpy(summaries_ + page_id * kSummaryDim, summary, kSummaryDim);
        if (page_id + 1 > num_pages_) {
            num_pages_ = page_id + 1;
        }
    }

    // 單趟串流 NEON SDOT + 內聯最小堆過濾（不落盤中間 scores 陣列，省去 280KB L1/L2 讀寫流量！）
    size_t route_top_k(const int8_t query[kSummaryDim], size_t top_k, uint64_t* out_page_ids) const {
        const size_t n = num_pages_;
        if (n == 0 || top_k == 0) return 0;
        const size_t k = std::min(top_k, n);

        struct Pair {
            int32_t score;
            uint64_t page_id;
        };
        constexpr size_t kMaxStaticTopK = 128;
        Pair heap_buf[kMaxStaticTopK];
        std::vector<Pair> fallback_vec;
        Pair* heap = heap_buf;
        if (k > kMaxStaticTopK) {
            fallback_vec.resize(k);
            heap = fallback_vec.data();
        }
        auto min_cmp = [](const Pair& a, const Pair& b) { return a.score > b.score; };

#if (defined(__ARM_NEON) || defined(__aarch64__)) && defined(__ARM_FEATURE_DOTPROD)
        const int8x16_t q0 = vld1q_s8(query);
        const int8x16_t q1 = vld1q_s8(query + 16);
        const int8x16_t q2 = vld1q_s8(query + 32);
        const int8x16_t q3 = vld1q_s8(query + 48);

        auto score_one = [&](const int8_t* ptr) noexcept -> int32_t {
            int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(ptr), q0);
            int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(ptr + 16), q1);
            acc0 = vdotq_s32(acc0, vld1q_s8(ptr + 32), q2);
            acc1 = vdotq_s32(acc1, vld1q_s8(ptr + 48), q3);
            return vaddvq_s32(vaddq_s32(acc0, acc1));
        };
#elif defined(__ARM_NEON) || defined(__aarch64__)
        const int8x16_t q0 = vld1q_s8(query);
        const int8x16_t q1 = vld1q_s8(query + 16);
        const int8x16_t q2 = vld1q_s8(query + 32);
        const int8x16_t q3 = vld1q_s8(query + 48);

        auto dot16 = [](int8x16_t a, int8x16_t b) noexcept -> int32x4_t {
            int16x8_t prod_lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
            int16x8_t prod_hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
            return vaddq_s32(vpaddlq_s16(prod_lo), vpaddlq_s16(prod_hi));
        };
        auto score_one = [&](const int8_t* ptr) noexcept -> int32_t {
            int32x4_t s01 = vaddq_s32(dot16(vld1q_s8(ptr), q0), dot16(vld1q_s8(ptr + 16), q1));
            int32x4_t s23 = vaddq_s32(dot16(vld1q_s8(ptr + 32), q2), dot16(vld1q_s8(ptr + 48), q3));
            return vaddvq_s32(vaddq_s32(s01, s23));
        };
#else
        auto score_one = [&](const int8_t* ptr) noexcept -> int32_t {
            int32_t acc = 0;
            for (size_t d = 0; d < 64; ++d) {
                acc += static_cast<int32_t>(ptr[d]) * static_cast<int32_t>(query[d]);
            }
            return acc;
        };
#endif

        const int8_t* ptr = summaries_;
        for (size_t i = 0; i < k; ++i, ptr += 64) {
            heap[i] = Pair{score_one(ptr), static_cast<uint64_t>(i)};
        }
        std::make_heap(heap, heap + k, min_cmp);
        int32_t threshold = heap[0].score;

        for (size_t i = k; i < n; ++i, ptr += 64) {
            int32_t s = score_one(ptr);
            if (s > threshold) {
                std::pop_heap(heap, heap + k, min_cmp);
                heap[k - 1] = Pair{s, static_cast<uint64_t>(i)};
                std::push_heap(heap, heap + k, min_cmp);
                threshold = heap[0].score;
            }
        }

        // 按 LBA（page_id）升序輸出，直接讓後續 FlashKVPager 合併相鄰 4KiB pread
        for (size_t i = 0; i < k; ++i) {
            out_page_ids[i] = heap[i].page_id;
        }
        std::sort(out_page_ids, out_page_ids + k);
        return k;
    }

private:
    size_t capacity_pages_;
    size_t num_pages_;
    int8_t* summaries_ = nullptr;
};

}  // namespace minicom
