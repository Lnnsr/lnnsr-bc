// SPDX-License-Identifier: MIT
#include "mixer.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

namespace bcmix::mixer {

void rank_candidates(const i64* stats, int selector_contexts, int candidates, u8* rank) {
    const i64* sums = stats;
    const i64* counts = stats + static_cast<std::size_t>(selector_contexts) * candidates;
    std::vector<int> order(candidates);
    for (int sc = 0; sc < selector_contexts; sc++) {
        const i64* s = sums + sc * candidates;
        const i64* n = counts + sc * candidates;
        auto count = [&](int q) { return std::max<i64>(n[q], 1); };
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return static_cast<double>(s[a]) * count(b) < static_cast<double>(s[b]) * count(a);
        });
        for (int q = 0; q < candidates; q++) {
            rank[sc * candidates + q] = static_cast<u8>(order[q]);
            rank[selector_contexts * candidates + sc * candidates + q] = static_cast<u8>(error_bucket(s[q], count(q)));
        }
    }
}

}  // namespace bcmix::mixer
