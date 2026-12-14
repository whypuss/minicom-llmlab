/**
 * minicom-llmlab — Android Dimensity 9400 FlashKVPager v2 + NEON SDOT Router 綜合基準壓測
 *
 * 一次實測三項核心工程門檻：
 *   [1/3] ARM64 NEON SDOT 1M Context (69,906 頁 × 64-dim INT8 = 4.27 MB/層) Top-32 路由延遲
 *   [2/3] Phase 0 無快取 (O_DIRECT / F_NOCACHE) 4KiB 隨機讀 IOPS 與 64 頁批次延遲 (P50 / P99)
 *   [3/3] Phase 2 固定 PageArena (0 malloc) + 跨層 Lookahead 連續解碼模擬 (Clock 命中率與單 Token 延遲)
 */

#include "flash_kv_pager.hpp"
#include "neon_idx_router.hpp"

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
    const size_t arena_slots = std::max<size_t>(64, (cache_mb * 1024ULL * 1024ULL) / minicom::kPageSize);

    std::cout << "========================================================================\n";
    std::cout << "minicom-llmlab — Android FlashKVPager v2 + NEON SDOT 基準壓測\n";
    std::cout << "========================================================================\n";
    std::cout << "測試檔路徑   : " << file_path << " (" << size_mb << " MB = " << total_pages << " 個 4KiB 頁)\n";
    std::cout << "背景 I/O 執行緒: " << threads << " | 固定 PageArena: " << cache_mb << " MB (" << arena_slots << " 槽位, 0 malloc)\n";

    // [1/3] 實測 1M Context (69,906 頁 × 64-dim INT8) ARM64 NEON SDOT Top-32 路由延遲
    {
        constexpr size_t kPages1M = 69906;  // 1,048,576 tokens / 15 tokens per page
        minicom::NeonIdxRouter router(kPages1M);
        std::mt19937 rng(42);
        int8_t buf[64];
        for (size_t p = 0; p < kPages1M; ++p) {
            for (size_t d = 0; d < 64; ++d) buf[d] = static_cast<int8_t>((rng() % 255) - 127);
            router.set_page_summary(p, buf);
        }
        int8_t query[64];
        for (size_t d = 0; d < 64; ++d) query[d] = static_cast<int8_t>((rng() % 255) - 127);

        uint64_t top_ids[32];
        // 預熱
        for (int w = 0; w < 10; ++w) router.route_top_k(query, 32, top_ids);

        constexpr int kRouteIters = 200;
        std::vector<double> route_us;
        route_us.reserve(kRouteIters);
        for (int it = 0; it < kRouteIters; ++it) {
            query[it & 63] = static_cast<int8_t>(query[it & 63] ^ 0x1F);
            auto t0 = Clock::now();
            router.route_top_k(query, 32, top_ids);
            route_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
        }

#if defined(__ARM_FEATURE_DOTPROD)
        const char* simd_tag = "ARM64 NEON SDOT (vdotq_s32)";
#elif defined(__ARM_NEON) || defined(__aarch64__)
        const char* simd_tag = "ARM64 NEON (vmull_s8)";
#else
        const char* simd_tag = "Scalar C++ Fallback";
#endif
        std::cout << "\n[1/3 NEON .idx 1M Context (69,906 頁 × 64d INT8) Top-32 路由]\n";
        std::cout << "  • 指令集路徑        : " << simd_tag << "\n";
        std::cout << "  • 單層掃描延遲 P50  : " << std::fixed << std::setprecision(1) << percentile(route_us, 0.50)
                  << " us (" << std::setprecision(3) << (percentile(route_us, 0.50) / 1000.0) << " ms)\n";
        std::cout << "  • 6 Global 層總路由 : " << std::setprecision(3) << (percentile(route_us, 0.50) * 6.0 / 1000.0)
                  << " ms/tok\n";
    }

    // 準備 .kv4k 測試檔
    minicom::FlashKVPager pager(file_path, arena_slots, threads, true);
    std::cout << "\nOS 快取繞過  : " << (pager.os_cache_bypassed() ? "已啟用 (O_DIRECT / F_NOCACHE)" : "未啟用 (POSIX_FADV_DONTNEED 兜底)") << "\n";
    if (!pager.io_cluster_cpus().empty()) {
        std::cout << "I/O 綁定叢集 : CPUs [";
        for (size_t i = 0; i < pager.io_cluster_cpus().size(); ++i) {
            std::cout << (i ? "," : "") << pager.io_cluster_cpus()[i];
        }
        std::cout << "] (天璣 9400 自動對應 4× Cortex-A720)\n";
    }

    pager.preallocate_pages(total_pages);
    auto t_write0 = Clock::now();
    {
        minicom::KVPage4K* page_buf = minicom::alloc_aligned_pages(1);
        for (uint64_t p = 0; p < total_pages; ++p) {
            page_buf->page_id = static_cast<uint32_t>(p);
            page_buf->layer_id = static_cast<uint32_t>(p % global_layers);
            page_buf->valid_tokens = 15;
            pager.write_page(p, *page_buf);
        }
        std::free(page_buf);
    }
    double write_sec = std::chrono::duration<double>(Clock::now() - t_write0).count();
    std::cout << "[準備完成] Append-only 寫入 " << size_mb << " MB 耗時 " << std::fixed << std::setprecision(2)
              << write_sec << " s (" << (static_cast<double>(size_mb) / std::max(1e-6, write_sec)) << " MB/s)\n";

    // [2/3] Phase 0 純裸盤 4KiB 隨機讀（用獨立 Arena 強制不重用頁，測真實無快取 IOPS）
    {
        minicom::FlashKVPager raw_pager(file_path, 128, threads, true);
        std::mt19937_64 rng(42);
        std::uniform_int_distribution<uint64_t> dist(0, total_pages - 1);

        constexpr size_t kBatch = 64;
        const size_t num_batches = 120;
        std::vector<double> batch_ms;
        batch_ms.reserve(num_batches);

        minicom::LayerPrefetchTicket ticket;
        uint64_t ids[kBatch];
        uint32_t slots[kBatch];

        auto t0 = Clock::now();
        for (size_t b = 0; b < num_batches; ++b) {
            for (size_t j = 0; j < kBatch; ++j) ids[j] = dist(rng);
            std::sort(ids, ids + kBatch);
            size_t uniq_n = static_cast<size_t>(std::unique(ids, ids + kBatch) - ids);

            auto tb0 = Clock::now();
            raw_pager.submit_lookahead(ids, uniq_n, slots, ticket);
            ticket.wait();
            batch_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - tb0).count());
        }
        double total_s = std::chrono::duration<double>(Clock::now() - t0).count();
        auto st = raw_pager.stats();
        double iops = static_cast<double>(st.disk_pages_read) / std::max(1e-6, total_s);

        std::cout << "\n[2/3 Phase 0 裸盤無快取 4KiB 隨機讀]\n";
        std::cout << "  • 實測隨機讀 IOPS   : " << std::fixed << std::setprecision(0) << iops << " IOPS\n";
        std::cout << "  • 64 頁批次延遲 P50 : " << std::setprecision(2) << percentile(batch_ms, 0.50) << " ms\n";
        std::cout << "  • 64 頁批次延遲 P99 : " << percentile(batch_ms, 0.99) << " ms\n";
    }

    // [3/3] Phase 2 模擬天璣 9400 6 Global 層解碼（釘選前 8 個 Sink 頁 + 相鄰 Token 65% 熱頁重用）
    for (uint64_t p = 0; p < std::min<uint64_t>(8, total_pages); ++p) {
        (void)pager.pin_page(p);
    }
    pager.reset_stats();

    std::mt19937_64 rng(123);
    std::uniform_int_distribution<uint64_t> cold_dist(8, total_pages - 1);
    std::uniform_real_distribution<double> prob(0.0, 1.0);

    const size_t total_req_per_tok = global_layers * top_k_per_layer;
    std::vector<uint64_t> active_set(total_req_per_tok);
    std::vector<uint64_t> sorted_req(total_req_per_tok);
    std::vector<uint32_t> out_slots(total_req_per_tok);
    for (auto& id : active_set) id = cold_dist(rng);

    minicom::LayerPrefetchTicket ticket;
    std::vector<double> token_io_ms;
    token_io_ms.reserve(sim_tokens);

    for (size_t tok = 0; tok < sim_tokens; ++tok) {
        for (size_t k = 0; k < active_set.size(); ++k) {
            if (k < 8) {
                active_set[k] = k;
            } else if (prob(rng) < 0.35) {
                active_set[k] = cold_dist(rng);
            }
        }
        sorted_req = active_set;
        std::sort(sorted_req.begin(), sorted_req.end());
        size_t uniq_n = static_cast<size_t>(std::unique(sorted_req.begin(), sorted_req.end()) - sorted_req.begin());

        auto tt0 = Clock::now();
        pager.submit_lookahead(sorted_req.data(), uniq_n, out_slots.data(), ticket);
        ticket.wait();
        token_io_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - tt0).count());
    }

    auto st2 = pager.stats();
    std::cout << "\n[3/3 Phase 2 零分配 PageArena 解碼模擬 (" << sim_tokens << " tokens × " << global_layers
              << " Global 層 × Top-" << top_k_per_layer << " 頁)]\n";
    std::cout << "  • Arena Clock 命中率 : " << std::fixed << std::setprecision(1) << (st2.hit_rate() * 100.0) << "%\n";
    std::cout << "  • 平均每 Token 實讀頁: " << std::setprecision(1)
              << (static_cast<double>(st2.disk_pages_read) / std::max<size_t>(1, sim_tokens))
              << " 頁/tok (合併後系統呼叫: "
              << (static_cast<double>(st2.coalesced_syscalls) / std::max<size_t>(1, sim_tokens)) << " 次/tok)\n";
    std::cout << "  • 每 Token I/O 耗時 P50: " << std::setprecision(2) << percentile(token_io_ms, 0.50) << " ms\n";
    std::cout << "  • 每 Token I/O 耗時 P99: " << percentile(token_io_ms, 0.99) << " ms\n";
    std::cout << "========================================================================\n";
    return 0;
}
