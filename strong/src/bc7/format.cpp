// SPDX-License-Identifier: MIT
#include "bc7/format.hpp"

namespace bcmix::bc7 {
namespace {

#include "bc7/partition_tables.inc"

Tables build_tables() {
    Tables t{};
    const ModeInfo modes[kModes] = {
        {3, 4, 0, 0, 4, 0, 1, 0, 3, 0}, {2, 6, 0, 0, 6, 0, 0, 1, 3, 0}, {3, 6, 0, 0, 5, 0, 0, 0, 2, 0},
        {2, 6, 0, 0, 7, 0, 1, 0, 2, 0}, {1, 0, 2, 1, 5, 6, 0, 0, 2, 3}, {1, 0, 2, 0, 7, 8, 0, 0, 2, 2},
        {1, 0, 0, 0, 7, 7, 1, 0, 4, 0}, {2, 6, 0, 0, 5, 5, 1, 0, 2, 0}};
    for (int m = 0; m < kModes; m++) {
        t.mode[m] = modes[m];
        const int ns = modes[m].subsets;
        for (int p = 0; p < 64; p++) {
            u32 map = 0;
            for (int texel = 0; texel < 16; texel++) {
                const int s = ns == 1 ? 0 : (ns == 2 ? kPartition2[p * 16 + texel] : kPartition3[p * 16 + texel]);
                map |= static_cast<u32>(s) << (2 * texel);
            }
            u16 anchors = 1;
            if (ns == 2) anchors |= static_cast<u16>(1 << kAnchor2[p]);
            if (ns == 3) anchors |= static_cast<u16>((1 << kAnchor3First[p]) | (1 << kAnchor3Second[p]));
            t.subset_map[m][p] = map;
            t.anchor_mask[m][p] = anchors;
        }
    }
    for (int bits = 0; bits <= 9; bits++)
        for (int v = 0; v < 512; v++) {
            if (bits == 0 || bits > 8 || v >= (1 << bits)) {
                t.expand[bits][v] = 255;
                continue;
            }
            const int x = v << (8 - bits);
            t.expand[bits][v] = static_cast<u8>(x | (x >> bits));
        }
    const u8 weights[28] = {0, 21, 43, 64, 0, 9, 18, 27, 37, 46, 55, 64, 0,  4,  9,  13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    for (int i = 0; i < 28; i++) t.weight[i] = weights[i];
    return t;
}

}  // namespace

const Tables& host_tables() {
    static const Tables t = build_tables();
    return t;
}

}  // namespace bcmix::bc7
