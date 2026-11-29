// SPDX-License-Identifier: MIT
// BC7 block layout: mode table, derived lookup tables and conversion between the 128-bit block and its fields.
#pragma once

#include <cstring>

#include "common.hpp"

namespace bcmix::bc7 {

struct ModeInfo {
    int subsets;
    int partition_bits;
    int rotation_bits;
    int selector_bits;    // index selection bit (mode 4)
    int color_bits;
    int alpha_bits;
    int unique_pbits;     // one p-bit per endpoint
    int shared_pbits;     // one p-bit per subset
    int index_bits;
    int index2_bits;      // second index set (modes 4 and 5)
};

constexpr int kModes = 8;
constexpr int kInvalidMode = 8;   // reserved mode: the block is kept as raw bits

struct Tables {
    ModeInfo mode[kModes];
    u32 subset_map[kModes][64];    // 2 bits per texel: its subset
    u16 anchor_mask[kModes][64];   // texels that store one index bit less
    u8 expand[10][512];            // expand[bits][v]: v (bits wide) widened to 8 bits; 255 when unused
    u8 weight[28];                 // interpolation weights: 2-bit indices at 0, 3-bit at 4, 4-bit at 12
};

const Tables& host_tables();

#if defined(__CUDACC__)
__device__ const Tables& device_tables();   // the device copy, defined and uploaded by gpu_decoder.cu
#endif

BCMIX_HD inline const Tables& tables() {
#if defined(__CUDA_ARCH__)
    return device_tables();
#else
    return host_tables();
#endif
}

// The fields of one block. E[channel][endpoint] are the stored (quantized) endpoint values, P the p-bits, I1 / I2
// the two index sets, `rot` the rotation in bits 0-1 and the index selector in bit 2. Blocks of the reserved mode
// 8 keep their bits in `raw`. `copy_source` (column + 1 within the row, 0 = none) tells pass 2 to copy the indices
// of an earlier block of the same row.
struct alignas(16) Block {
    u8 mode, part, rot;
    u8 E[4][6];
    u8 P[6];
    u8 I1[16], I2[16];
    u8 raw[16];
    u16 copy_source;
    u8 pad[12];
};
static_assert(sizeof(Block) == 96, "Block layout");
constexpr int kHeaderBytes = 36;   // mode .. P: the part of a block neighbours need in pass 1

struct Bits128 {
    u64 w[2];
    BCMIX_HD u32 get(int off, int n) const {
        if (!n) return 0;
        const int wi = off >> 6, sh = off & 63;
        u64 v = w[wi] >> sh;
        if (sh + n > 64) v |= w[wi + 1] << (64 - sh);
        return static_cast<u32>(v & ((1ull << n) - 1));
    }
    BCMIX_HD void put(int off, int n, u32 v) {
        if (!n) return;
        const int wi = off >> 6, sh = off & 63;
        w[wi] |= static_cast<u64>(v) << sh;
        if (sh + n > 64) w[wi + 1] |= static_cast<u64>(v) >> (64 - sh);
    }
};

BCMIX_HD inline int pbit_count(const ModeInfo& m) {
    return m.unique_pbits ? 2 * m.subsets : (m.shared_pbits ? m.subsets : 0);
}

inline void parse(const u8* src, Block& b) {
    std::memset(&b, 0, sizeof b);
    Bits128 bits;
    std::memcpy(bits.w, src, 16);
    int m = 0;
    while (m < kModes && !((src[0] >> m) & 1)) m++;
    b.mode = static_cast<u8>(m);
    if (m == kInvalidMode) {
        std::memcpy(b.raw, src, 16);
        return;
    }
    const ModeInfo& M = host_tables().mode[m];
    int off = m + 1;
    b.part = static_cast<u8>(bits.get(off, M.partition_bits)); off += M.partition_bits;
    const u32 rot = bits.get(off, M.rotation_bits); off += M.rotation_bits;
    const u32 sel = bits.get(off, M.selector_bits); off += M.selector_bits;
    b.rot = static_cast<u8>(rot | (sel << 2));
    const int ne = 2 * M.subsets;
    for (int c = 0; c < 3; c++)
        for (int e = 0; e < ne; e++, off += M.color_bits) b.E[c][e] = static_cast<u8>(bits.get(off, M.color_bits));
    if (M.alpha_bits)
        for (int e = 0; e < ne; e++, off += M.alpha_bits) b.E[3][e] = static_cast<u8>(bits.get(off, M.alpha_bits));
    for (int k = 0; k < pbit_count(M); k++, off++) b.P[k] = static_cast<u8>(bits.get(off, 1));
    const u16 anchors = host_tables().anchor_mask[m][b.part];
    for (int t = 0; t < 16; t++) {
        const int n = M.index_bits - ((anchors >> t) & 1);
        b.I1[t] = static_cast<u8>(bits.get(off, n));
        off += n;
    }
    if (M.index2_bits)
        for (int t = 0; t < 16; t++) {
            const int n = M.index2_bits - (t == 0);
            b.I2[t] = static_cast<u8>(bits.get(off, n));
            off += n;
        }
}

BCMIX_HD inline void serialize(const Block& b, u8* dst) {
    const int m = b.mode;
    if (m == kInvalidMode) {
        for (int i = 0; i < 16; i++) dst[i] = b.raw[i];
        return;
    }
    Bits128 bits = {{0, 0}};
    const ModeInfo& M = tables().mode[m];
    int off = m + 1;
    bits.put(m, 1, 1);
    bits.put(off, M.partition_bits, b.part); off += M.partition_bits;
    bits.put(off, M.rotation_bits, b.rot & 3); off += M.rotation_bits;
    bits.put(off, M.selector_bits, b.rot >> 2); off += M.selector_bits;
    const int ne = 2 * M.subsets;
    for (int c = 0; c < 3; c++)
        for (int e = 0; e < ne; e++, off += M.color_bits) bits.put(off, M.color_bits, b.E[c][e]);
    if (M.alpha_bits)
        for (int e = 0; e < ne; e++, off += M.alpha_bits) bits.put(off, M.alpha_bits, b.E[3][e]);
    for (int k = 0; k < pbit_count(M); k++, off++) bits.put(off, 1, b.P[k]);
    const u16 anchors = tables().anchor_mask[m][b.part];
    for (int t = 0; t < 16; t++) {
        const int n = M.index_bits - ((anchors >> t) & 1);
        bits.put(off, n, b.I1[t]);
        off += n;
    }
    if (M.index2_bits)
        for (int t = 0; t < 16; t++) {
            const int n = M.index2_bits - (t == 0);
            bits.put(off, n, b.I2[t]);
            off += n;
        }
    for (int i = 0; i < 16; i++) dst[i] = static_cast<u8>(bits.w[i >> 3] >> (8 * (i & 7)));
}

// Channel width of mode m (alpha: own width, or the colour width for modes 6 and 7, else none).
BCMIX_HD inline int channel_bits(int m, int c) {
    const ModeInfo& M = tables().mode[m];
    return c < 3 ? M.color_bits : (M.alpha_bits > 0 ? M.alpha_bits : (m >= 6 ? M.color_bits : 0));
}

BCMIX_HD inline bool has_pbit(int m, int c) {
    if (c == 3 && (m == 4 || m == 5)) return false;
    return m == 0 || m == 1 || m == 3 || m == 6 || m == 7;
}

// Endpoint e of channel c widened to 8 bits (with its p-bit).
BCMIX_HD inline int endpoint8(int m, int c, int e, int v, const u8* P) {
    const int bits = channel_bits(m, c);
    if (bits == 0) return 255;
    if (has_pbit(m, c)) {
        const int pv = m == 1 ? P[e >> 1] : P[e];
        return tables().expand[bits + 1][(v << 1) | pv];
    }
    return tables().expand[bits][v];
}

BCMIX_HD inline int subset_of(int m, int part, int t) {
    return tables().mode[m].subsets == 1 ? 0 : static_cast<int>((tables().subset_map[m][part] >> (2 * t)) & 3);
}

BCMIX_HD inline int first_texel(int m, int part, int s) {
    for (int t = 0; t < 16; t++)
        if (subset_of(m, part, t) == s) return t;
    return 0;
}

}  // namespace bcmix::bc7
