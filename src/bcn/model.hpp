// SPDX-License-Identifier: MIT
// The BC1 / BC4 / BC5 model apart from endpoints: block copies and the pixel-domain index model. Conventions as
// in bc7/model.hpp; the format code f is 1, 4 or 5.
#pragma once

#include <vector>

#include "bcn/endpoints.hpp"
#include "tables.hpp"

namespace bcmix::bcn {

enum Pass1Group { kBlockMatchGroup, kIndexCopyGroup };
constexpr int kCopyWindow = 16;
constexpr int kLeftIndexStates = 9;                        // left texel's index in the block, 8 = none
constexpr int kIndexContexts = 2 * 8 * 3 * kLeftIndexStates;

inline std::vector<TableSpec> pass1_specs() { return {{9, kCopyWindow + 1}, {4, kCopyWindow + 1}}; }
inline std::vector<TableSpec> pass2_specs(int f) {
    const TableSpec set{kIndexContexts, f == 1 ? 4 : 8};
    return index_sets(f) == 2 ? std::vector<TableSpec>{set, set} : std::vector<TableSpec>{set};
}

struct RowState {
    int match1 = 0, match2 = 0;
    int index_copy = 0;
};

BCMIX_HD inline bool same_indices(const Block& a, const Block& b) {
    for (int t = 0; t < 16; t++)
        if (a.I1[t] != b.I1[t] || a.I2[t] != b.I2[t]) return false;
    return true;
}

BCMIX_HD inline bool same_block(const Block& a, const Block& b) {
    for (int c = 0; c < 3; c++)
        if (a.E[c][0] != b.E[c][0] || a.E[c][1] != b.E[c][1]) return false;
    return same_indices(a, b);
}

// Block match (copy one of the 16 blocks to the left), else index copy (the indices of one of them). Returns true
// if the endpoints follow.
template <class Coder>
BCMIX_HD bool code_header(Coder& cd, const Block* original, Block& k, const Block* row, int i, int x0,
                          RowState& rs, bool& copied) {
    copied = false;
    k.copy_source = 0;
    int distance = 0;
    if (i > 0) {
        int target = 0;
        if (original)
            for (int d = 1; d <= kCopyWindow && d <= i && !target; d++)
                if (same_block(row[i - d], *original)) target = d;
        const int ctx = (rs.match1 < 2 ? rs.match1 : 2) * 3 + (rs.match2 < 2 ? rs.match2 : 2);
        distance = cd.symbol(kBlockMatchGroup, ctx, target);
        if (distance > i) distance = i;   // only a corrupt stream gets here: stay inside the row
    }
    rs.match2 = rs.match1;
    rs.match1 = distance;
    if (distance) {
        const Block& s = row[i - distance];
        for (int c = 0; c < 3; c++) {
            k.E[c][0] = s.E[c][0];
            k.E[c][1] = s.E[c][1];
        }
        k.copy_source = static_cast<u16>(x0 + i - distance + 1);
        rs.index_copy = 0;
        copied = true;
        return false;
    }
    int copy = 0;
    if (i > 0) {
        int target = 0;
        if (original)
            for (int d = 1; d <= kCopyWindow && d <= i && !target; d++)
                if (same_indices(row[i - d], *original)) target = d;
        copy = cd.symbol(kIndexCopyGroup, (i > 1 ? 2 : 0) + rs.index_copy, target);
        if (copy > i) copy = i;
        if (copy) k.copy_source = static_cast<u16>(x0 + i - copy + 1);
    }
    rs.index_copy = copy ? 1 : 0;
    return true;
}

// Per-block records for pass 2: palette (words 0-7; BC1: four RGB entries, BC4 / BC5: set h in words 2h, 2h + 1,
// one byte per entry), palette steps (words 8, 9: squared distance between neighbouring entries + 1), word 10 =
// palette types | copy source << 16.
constexpr int kRecordWords = 11;

BCMIX_HD inline void write_records(int f, const Block& k, u32* r) {
    u32 six = 0;
    if (f == 1) {
        const u32 c0 = (static_cast<u32>(k.E[0][0]) << 11) | (static_cast<u32>(k.E[1][0]) << 5) | k.E[2][0];
        const u32 c1 = (static_cast<u32>(k.E[0][1]) << 11) | (static_cast<u32>(k.E[1][1]) << 5) | k.E[2][1];
        six = c0 <= c1 ? 1 : 0;
        int pal[4][3], length2 = 0;
        for (int c = 0; c < 3; c++) {
            const int a = expand(1, c, k.E[c][0]), b = expand(1, c, k.E[c][1]);
            pal[0][c] = a;
            pal[1][c] = b;
            if (!six) {
                pal[2][c] = (2 * a + b) / 3;
                pal[3][c] = (a + 2 * b) / 3;
            } else {
                pal[2][c] = (a + b) / 2;
                pal[3][c] = 0;
            }
            length2 += (b - a) * (b - a);
        }
        for (int j = 0; j < 4; j++)
            r[j] = static_cast<u32>(pal[j][0]) | (static_cast<u32>(pal[j][1]) << 8) | (static_cast<u32>(pal[j][2]) << 16);
        const int n1 = six ? 2 : 3;
        r[8] = static_cast<u32>(length2 / (n1 * n1) + 1);
    } else {
        for (int h = 0; h < index_sets(f); h++) {
            const int a = k.E[h][0], b = k.E[h][1];
            const bool six_values = a <= b;
            int v[8];
            v[0] = a;
            v[1] = b;
            if (!six_values) {
                for (int i = 2; i < 8; i++) v[i] = ((8 - i) * a + (i - 1) * b) / 7;
            } else {
                for (int i = 2; i < 6; i++) v[i] = ((6 - i) * a + (i - 1) * b) / 5;
                v[6] = 0;
                v[7] = 255;
            }
            if (six_values) six |= 1u << h;
            r[2 * h] = static_cast<u32>(v[0]) | (static_cast<u32>(v[1]) << 8) | (static_cast<u32>(v[2]) << 16) | (static_cast<u32>(v[3]) << 24);
            r[2 * h + 1] = static_cast<u32>(v[4]) | (static_cast<u32>(v[5]) << 8) | (static_cast<u32>(v[6]) << 16) | (static_cast<u32>(v[7]) << 24);
            const int n1 = six_values ? 5 : 7;
            r[8 + h] = static_cast<u32>((b - a) * (b - a) / (n1 * n1) + 1);
        }
    }
    r[10] = six | (static_cast<u32>(k.copy_source) << 16);
}

// Pass 2 for texel (x, y): context = palette type, nearest palette entry to the MED prediction, confidence and the
// left texel's index in the block. Returns the decoded pixel (byte c = channel c).
template <class Coder>
BCMIX_HD u32 code_texel(Coder& cd, int f, const u32* records, Block* blocks, int bw, int x, int y, u32 pa, u32 pb,
                        u32 pc, bool has_left, bool has_top) {
    const std::size_t gb = static_cast<std::size_t>(y >> 2) * bw + (x >> 2);
    const u32* r = records + gb * kRecordWords;
    const int t = (y & 3) * 4 + (x & 3);
    int pred[3];
    for (int c = 0; c < 3; c++) {
        const int a = (pa >> (8 * c)) & 255, b = (pb >> (8 * c)) & 255, d = (pc >> (8 * c)) & 255;
        pred[c] = (has_left && has_top) ? mixer::med3(a, b, d) : (has_left ? a : (has_top ? b : 128));
    }
    Block& k = blocks[gb];
    const u32 six = r[10] & 0xffff, copy_source = r[10] >> 16;
    const Block* source = copy_source ? &blocks[static_cast<std::size_t>(y >> 2) * bw + (copy_source - 1)] : nullptr;
    if (f == 1) {
        int s;
        if (source) {
            s = source->I1[t];
        } else {
            int best = 0, best_dist = 1 << 30;
            for (int j = 0; j < 4; j++) {
                int dist = 0;
                for (int c = 0; c < 3; c++) {
                    const int dd = pred[c] - static_cast<int>((r[j] >> (8 * c)) & 255);
                    dist += dd * dd;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best = j;
                }
            }
            const int step = static_cast<int>(r[8]);
            const int confidence = best_dist * 16 <= step ? 0 : (best_dist * 2 <= step ? 1 : 2);
            const int left = (x & 3) ? k.I1[t - 1] : 8;
            s = cd.index(0, ((((six & 1) * 8 + best) * 3 + confidence) * kLeftIndexStates) + left, k.I1[t]);
        }
        k.I1[t] = static_cast<u8>(s);
        return r[s];
    }
    u32 pixel = 0;
    for (int h = 0; h < index_sets(f); h++) {
        const u32 w0 = r[2 * h], w1 = r[2 * h + 1];
        u8* indices = h ? k.I2 : k.I1;
        int s;
        if (source) {
            s = h ? source->I2[t] : source->I1[t];
        } else {
            int best = 0, best_dist = 1 << 30;
            for (int j = 0; j < 8; j++) {
                const int v = static_cast<int>(((j < 4 ? w0 : w1) >> (8 * (j & 3))) & 255), dd = pred[h] - v;
                if (dd * dd < best_dist) {
                    best_dist = dd * dd;
                    best = j;
                }
            }
            const int step = static_cast<int>(r[8 + h]);
            const int confidence = best_dist * 16 <= step ? 0 : (best_dist * 2 <= step ? 1 : 2);
            const int left = (x & 3) ? indices[t - 1] : 8;
            s = cd.index(h, (((((six >> h) & 1) * 8 + best) * 3 + confidence) * kLeftIndexStates) + left, indices[t]);
        }
        indices[t] = static_cast<u8>(s);
        pixel |= (((s < 4 ? w0 : w1) >> (8 * (s & 3))) & 255) << (8 * h);
    }
    return pixel;
}

}  // namespace bcmix::bcn
