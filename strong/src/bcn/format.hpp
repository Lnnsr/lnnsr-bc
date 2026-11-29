// SPDX-License-Identifier: MIT
// BC1, BC4 and BC5 blocks: one subset, two endpoints of 1-3 channels (BC1: RGB 5:6:5; BC4: one 8-bit channel;
// BC5: two BC4 halves), 2-bit (BC1) or 3-bit indices. The endpoint order selects the palette type.
#pragma once

#include <cstring>

#include "common.hpp"

namespace bcmix::bcn {

// E[channel][endpoint]; I1 / I2: the indices of the first and (BC5) second channel; `copy_source` as in BC7
// (column + 1 within the row, 0 = none).
struct alignas(16) Block {
    u8 E[3][2];
    u8 pad0[2];
    u8 I1[16], I2[16];
    u16 copy_source;
    u8 pad[6];
};
static_assert(sizeof(Block) == 48, "Block layout");
constexpr int kHeaderBytes = 8;   // E and padding: the part of a block that neighbours need in pass 1

BCMIX_HD inline int channels(int f) { return f == 1 ? 3 : (f == 4 ? 1 : 2); }
BCMIX_HD inline int index_sets(int f) { return f == 5 ? 2 : 1; }
BCMIX_HD inline int channel_bits(int f, int c) { return f == 1 ? (c == 1 ? 6 : 5) : 8; }
BCMIX_HD inline int expand(int f, int c, int v) {
    return f == 1 ? (c == 1 ? ((v << 2) | (v >> 4)) : ((v << 3) | (v >> 2))) : v;
}

inline void parse(int f, const u8* s, Block& b) {
    std::memset(&b, 0, sizeof b);
    if (f == 1) {
        const u32 c0 = s[0] | (s[1] << 8), c1 = s[2] | (s[3] << 8);
        const u32 ix = s[4] | (s[5] << 8) | (s[6] << 16) | (static_cast<u32>(s[7]) << 24);
        b.E[0][0] = static_cast<u8>(c0 >> 11);
        b.E[1][0] = static_cast<u8>((c0 >> 5) & 63);
        b.E[2][0] = static_cast<u8>(c0 & 31);
        b.E[0][1] = static_cast<u8>(c1 >> 11);
        b.E[1][1] = static_cast<u8>((c1 >> 5) & 63);
        b.E[2][1] = static_cast<u8>(c1 & 31);
        for (int t = 0; t < 16; t++) b.I1[t] = static_cast<u8>((ix >> (2 * t)) & 3);
        return;
    }
    for (int h = 0; h < index_sets(f); h++) {
        const u8* q = s + 8 * h;
        b.E[h][0] = q[0];
        b.E[h][1] = q[1];
        u64 ix = 0;
        for (int i = 0; i < 6; i++) ix |= static_cast<u64>(q[2 + i]) << (8 * i);
        u8* I = h ? b.I2 : b.I1;
        for (int t = 0; t < 16; t++) I[t] = static_cast<u8>((ix >> (3 * t)) & 7);
    }
}

BCMIX_HD inline void serialize(int f, const Block& b, u8* d) {
    if (f == 1) {
        const u32 c0 = (static_cast<u32>(b.E[0][0]) << 11) | (static_cast<u32>(b.E[1][0]) << 5) | b.E[2][0];
        const u32 c1 = (static_cast<u32>(b.E[0][1]) << 11) | (static_cast<u32>(b.E[1][1]) << 5) | b.E[2][1];
        u32 ix = 0;
        for (int t = 0; t < 16; t++) ix |= static_cast<u32>(b.I1[t]) << (2 * t);
        d[0] = static_cast<u8>(c0);
        d[1] = static_cast<u8>(c0 >> 8);
        d[2] = static_cast<u8>(c1);
        d[3] = static_cast<u8>(c1 >> 8);
        for (int i = 0; i < 4; i++) d[4 + i] = static_cast<u8>(ix >> (8 * i));
        return;
    }
    for (int h = 0; h < index_sets(f); h++) {
        u8* q = d + 8 * h;
        const u8* I = h ? b.I2 : b.I1;
        u64 ix = 0;
        for (int t = 0; t < 16; t++) ix |= static_cast<u64>(I[t]) << (3 * t);
        q[0] = b.E[h][0];
        q[1] = b.E[h][1];
        for (int i = 0; i < 6; i++) q[2 + i] = static_cast<u8>(ix >> (8 * i));
    }
}

}  // namespace bcmix::bcn
