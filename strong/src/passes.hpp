// SPDX-License-Identifier: MIT
// The coding passes on the CPU, in exactly the order in which the GPU decoder (gpu_decoder.cu) runs them:
//   pass 1:  per band of kPass1Band block rows and segment of kSegment columns, lane j (block row r0 + j) codes
//            column x0 + s - j at step s. The endpoint bits of a step are coded in lockstep: every lane reads the
//            shared model state, then every lane adds its updates.
//   records: per block, what pass 2 needs (palettes, copy source).
//   pass 2:  per band of kPass2Band texel rows, row by row, texel by texel.
// The encoder, the reference decoder and training run these with different coders.
#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

#include "codec.hpp"
#include "mixer.hpp"

namespace bcmix {

// The number of CPUs this process may run on.
inline int hardware_threads() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) return std::max(1, CPU_COUNT(&set));
#endif
    return static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

// Runs fn(i, worker) for i in [0, n) on up to `threads` threads (0: hardware_threads()); worker is in
// [0, worker_count(n, threads)). The first exception is rethrown after all threads have stopped.
inline int worker_count(std::size_t n, int threads) {
    const std::size_t t = static_cast<std::size_t>(threads > 0 ? threads : hardware_threads());
    return static_cast<int>(std::max<std::size_t>(1, std::min(t, n)));
}

template <class Fn>
void parallel_for(std::size_t n, int threads, Fn&& fn) {
    const int workers = worker_count(n, threads);
    std::atomic<std::size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto work = [&](int worker) {
        for (;;) {
            const std::size_t i = next++;
            if (i >= n) return;
            try {
                fn(i, worker);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
                next = n;
            }
        }
    };
    std::vector<std::thread> pool;
    try {
        for (int w = 1; w < workers; w++) pool.emplace_back(work, w);
    } catch (...) {   // no thread could be started: stop the ones that were
        next = n;
        for (auto& t : pool) t.join();
        throw;
    }
    work(0);
    for (auto& t : pool) t.join();
    if (error) std::rethrow_exception(error);
}

// The adaptive endpoint-model state of one band segment (one GPU warp).
template <class Codec>
struct BandModel {
    std::vector<mixer::Count> counts;
    std::vector<int> weights;

    BandModel()
        : counts(static_cast<std::size_t>(Codec::kEndpointContexts) * mixer::kAdaptiveSlots, 0),
          weights(Codec::kWeightWords, mixer::kWeightInit) {}
    void reset() {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(weights.begin(), weights.end(), mixer::kWeightInit);
    }
    mixer::State state(const i16* static_table, const u8* rank, u64* static_counts = nullptr,
                       i64* selector_stats = nullptr) {
        return {counts.data(), weights.data(), static_table, rank, static_counts, selector_stats};
    }
};

// Pass 1 of one band segment. `coders[j]` codes block row r0 + j. `originals` is nullptr when decoding; when
// encoding, `blocks` must start as a copy of `originals` (copy decisions compare the original blocks, and pass 1
// rewrites headers and endpoints with the same values). Returns the number of blocks coded as whole copies.
template <class Codec, class Coder>
std::size_t code_pass1_segment(const Codec& codec, const mixer::State& S, typename Codec::Block* blocks,
                               const typename Codec::Block* originals, int bw, int bh, int r0, int segment,
                               Coder* coders) {
    using Block = typename Codec::Block;
    const int rows = std::min(kPass1Band, bh - r0), x0 = segment * kSegment, len = std::min(kSegment, bw - x0);
    const mixer::Lut lut{mixer::kStretchTable, mixer::kSquashTable};
    std::vector<typename Codec::Lane> lanes(static_cast<std::size_t>(rows));
    std::vector<typename Codec::RowState> row_states(static_cast<std::size_t>(rows));
    std::vector<char> active(static_cast<std::size_t>(rows));
    std::size_t copied = 0;
    for (int s = 0; s < len + rows - 1; s++) {
        for (int j = 0; j < rows; j++) {
            active[j] = 0;
            const int i = s - j;
            if (i < 0 || i >= len) continue;
            Block* row = blocks + static_cast<std::size_t>(r0 + j) * bw + x0;
            const Block* left = i > 0 ? &row[i - 1] : nullptr;
            const Block* top = j > 0 ? &row[i - bw] : nullptr;
            const Block* top_left = left && top ? &row[i - 1 - bw] : nullptr;
            const Block* original = originals ? originals + (&row[i] - blocks) : nullptr;
            const Block* match = nullptr;
            bool whole_copy = false;
            if (codec.code_header(coders[j], original, row[i], row, i, x0, left, top, row_states[j], match,
                                  whole_copy)) {
                codec.begin(lanes[j], row[i], left, top, top_left, match, original);
                active[j] = 1;
            }
            copied += whole_copy;
        }
        for (;;) {
            bool any = false;
            for (int j = 0; j < rows; j++)
                if (active[j] && lanes[j].more()) {
                    lanes[j].read(coders[j], S, lut);
                    any = true;
                }
            if (!any) break;
            for (int j = 0; j < rows; j++)
                if (active[j]) lanes[j].update(S);
        }
    }
    return copied;
}

template <class Codec>
void write_all_records(const Codec& codec, const typename Codec::Block* blocks, std::size_t n, u32* records) {
    for (std::size_t b = 0; b < n; b++) codec.write_records(blocks[b], records + b * Codec::kRecordWords);
}

// Pass 2 of the texel rows y0 .. y0 + rows - 1 (one band); `coders[j]` codes row y0 + j.
template <class Codec, class Coder>
void code_pass2_band(const Codec& codec, const u32* records, typename Codec::Block* blocks, int bw, int y0,
                     int rows, Coder* coders) {
    const int width = 4 * bw;
    std::vector<u32> above(static_cast<std::size_t>(width)), current(static_cast<std::size_t>(width));
    for (int j = 0; j < rows; j++) {
        for (int x = 0; x < width; x++) {
            const bool has_left = x > 0, has_top = j > 0;
            const u32 pa = has_left ? current[x - 1] : 0, pb = has_top ? above[x] : 0;
            const u32 pc = has_left && has_top ? above[x - 1] : 0;
            current[x] = codec.code_texel(coders[j], records, blocks, bw, x, y0 + j, pa, pb, pc, has_left, has_top);
        }
        std::swap(above, current);
    }
}

// Counts the table-coded symbols of a texture (the endpoints, coded by the endpoint model, are not needed: every
// header and index context depends only on known blocks). Adds to pass1 / pass2.
template <class Codec>
void count_symbols(const Codec& codec, const std::vector<typename Codec::Block>& originals, int bw, int bh,
                   TableCounts& pass1, TableCounts& pass2) {
    using Block = typename Codec::Block;
    std::vector<Block> blocks = originals;
    SymbolCounter counter{&pass1};
    for (int r = 0; r < bh; r++)
        for (int x0 = 0; x0 < bw; x0 += kSegment) {
            typename Codec::RowState rs;
            Block* row = &blocks[static_cast<std::size_t>(r) * bw + x0];
            for (int i = 0; i < std::min(kSegment, bw - x0); i++) {
                const Block* left = i > 0 ? &row[i - 1] : nullptr;
                const Block* top = r % kPass1Band ? &row[i - bw] : nullptr;
                const Block* match;
                bool whole_copy;
                codec.code_header(counter, &originals[&row[i] - blocks.data()], row[i], row, i, x0, left, top, rs,
                                  match, whole_copy);
            }
        }
    std::vector<u32> records(blocks.size() * Codec::kRecordWords);
    write_all_records(codec, blocks.data(), blocks.size(), records.data());
    std::vector<SymbolCounter> counters(kPass2Band, SymbolCounter{&pass2});
    for (int y0 = 0; y0 < 4 * bh; y0 += kPass2Band)
        code_pass2_band(codec, records.data(), blocks.data(), bw, y0, std::min(kPass2Band, 4 * bh - y0),
                        counters.data());
}

}  // namespace bcmix
