// SPDX-License-Identifier: MIT
// Exhaustive check that the integer-only slot probability (mixer::count_probability_integer) equals the
// single-precision formula of the format (mixer::count_probability, docs/format.md) for all 2^32 pairs of 16-bit
// counts. A decoder whose float division is not correctly rounded can use the integer routine instead.
// Usage: bcmix_probability_check [threads]      (a few seconds on 8 cores)
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "mixer.hpp"

int main(int argc, char** argv) {
    using bcmix::u32;
    using bcmix::u64;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned threads = argc > 1 ? static_cast<unsigned>(std::max(1, std::atoi(argv[1]))) : hw;
    std::atomic<u32> next_n1{0};
    std::atomic<u64> mismatches{0}, pairs{0};
    std::atomic<u64> sum_float{0}, sum_integer{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; t++)
        pool.emplace_back([&] {
            for (;;) {
                const u32 n1 = next_n1.fetch_add(1);
                if (n1 > 0xffff) break;
                u64 bad = 0, sf = 0, si = 0;
                for (u32 n0 = 0; n0 <= 0xffff; n0++) {
                    const bcmix::mixer::Count c = n0 | (n1 << 16);
                    const int pf = bcmix::mixer::count_probability(c);
                    const int pi = bcmix::mixer::count_probability_integer(c);
                    sf += static_cast<u64>(pf);
                    si += static_cast<u64>(pi);
                    if (pf != pi) {
                        if (bad == 0) std::printf("mismatch at n0=%u n1=%u: float %d, integer %d\n", n0, n1, pf, pi);
                        bad++;
                    }
                }
                mismatches += bad;
                pairs += 0x10000;
                sum_float += sf;
                sum_integer += si;
            }
        });
    for (auto& th : pool) th.join();
    std::printf("%llu pairs, %llu mismatches; sum of p: float %llu, integer %llu\n",
                static_cast<unsigned long long>(pairs.load()), static_cast<unsigned long long>(mismatches.load()),
                static_cast<unsigned long long>(sum_float.load()), static_cast<unsigned long long>(sum_integer.load()));
    const bool ok = mismatches == 0 && pairs == (u64{1} << 32) && sum_float == sum_integer;
    std::printf(ok ? "integer and float probabilities agree on every count\n" : "CHECK FAILED\n");
    return ok ? 0 : 1;
}
