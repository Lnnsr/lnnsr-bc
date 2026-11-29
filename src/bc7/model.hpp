// SPDX-License-Identifier: MIT
// The BC7 model apart from endpoints: block headers, copies, and the pixel-domain index model.
//
// Every function takes a coder and `original` (the block being encoded; nullptr when decoding). With an encoding
// coder it records the original's values, with a decoding coder it reconstructs them, so encoder and decoders run
// the same code.
#pragma once

#include <vector>

#include "bc7/endpoints.hpp"
#include "tables.hpp"

namespace bcmix::bc7 {

enum Pass1Group { kModeGroup, kPartitionGroup, kRotationGroup, kPbitGroup, kIndexCopyGroup, kBlockMatchGroup };
constexpr int kCopyWindow = 16;            // a block may copy one of the 16 blocks to its left
constexpr int kIndexCopyCandidates = 4;
constexpr int kIndexContexts = kModes * 2 * 16 * 3;

inline std::vector<TableSpec> pass1_specs() {
    return {{81, 9},                      // mode | modes of the left and top blocks
            {kModes * 65, 64},            // partition | mode, left partition
            {kModes * 9, 8},              // rotation and selector | mode, left value
            {kModes * 6 * 3, 2},          // p-bit | mode, position, left p-bit
            {kModes * 2 * 2, kIndexCopyCandidates + 1},
            {9, kCopyWindow + 1}};
}
inline std::vector<TableSpec> pass2_specs() { return {{kIndexContexts, 16}, {kIndexContexts, 16}}; }

// The column of the row's last block with each (mode, partition): a 32-entry direct-mapped cache.
struct LastMatch {
    u16 key[32], column[32];
    BCMIX_HD LastMatch() {
        for (int i = 0; i < 32; i++) key[i] = 0;
    }
    BCMIX_HD static int slot(int k) { return (k ^ (k >> 5)) & 31; }
    BCMIX_HD int get(int m, int part) const {
        const int k = m * 64 + part, i = slot(k);
        return key[i] == k + 1 ? column[i] : -1;
    }
    BCMIX_HD void put(int m, int part, int col) {
        const int k = m * 64 + part, i = slot(k);
        key[i] = static_cast<u16>(k + 1);
        column[i] = static_cast<u16>(col);
    }
};

// Per lane (block row) state of pass 1.
struct RowState {
    LastMatch last;
    int match1 = 0, match2 = 0;   // the row's last two block-match symbols
    int index_copy = 0;           // the last index-copy flag
};

// Equal block fields (mode .. raw; not the padding or copy_source).
BCMIX_HD inline bool same_block(const Block& a, const Block& b) {
    const u8* p = reinterpret_cast<const u8*>(&a);
    const u8* q = reinterpret_cast<const u8*>(&b);
    for (int i = 0; i < static_cast<int>(offsetof(Block, raw) + sizeof a.raw); i++)
        if (p[i] != q[i]) return false;
    return true;
}

BCMIX_HD inline bool same_indices(const Block& a, const Block& b) {
    for (int t = 0; t < 16; t++)
        if (a.I1[t] != b.I1[t] || a.I2[t] != b.I2[t]) return false;
    return true;
}

// The block of endpoint context 8: the left block if it has k's mode and partition, else the last block of the
// row with them (nullptr if there is none).
BCMIX_HD inline const Block* find_match(const Block& k, const Block* left, const Block* row, const LastMatch& last) {
    if (left && left->mode == k.mode && left->part == k.part) return left;
    const int col = last.get(k.mode, k.part);
    return col >= 0 ? &row[col] : nullptr;
}

// Mode, partition, rotation and p-bits (p-bits before the endpoints: the endpoint model predicts in 8-bit colour).
// Returns false for a reserved-mode block, whose 128 bits are then coded raw.
template <class Coder>
BCMIX_HD bool code_mode_fields(Coder& cd, const Block* original, Block& k, const Block* left, const Block* top) {
    const int mode_left = left ? left->mode : kInvalidMode, mode_top = top ? top->mode : kInvalidMode;
    k.mode = static_cast<u8>(cd.symbol(kModeGroup, mode_left * 9 + mode_top, original ? original->mode : 0));
    const int m = k.mode;
    k.part = 0;
    k.rot = 0;
    if (m == kInvalidMode) {
        for (int i = 0; i < 16; i++) k.raw[i] = static_cast<u8>(cd.raw(8, original ? original->raw[i] : 0));
        return false;
    }
    const ModeInfo& M = tables().mode[m];
    const bool same_left = left && mode_left == m;
    if (M.subsets > 1)
        k.part = static_cast<u8>(cd.symbol(kPartitionGroup, m * 65 + (same_left ? left->part : 64), original ? original->part : 0));
    if (m == 4 || m == 5)
        k.rot = static_cast<u8>(cd.symbol(kRotationGroup, m * 9 + (same_left ? left->rot : 8), original ? original->rot : 0));
    for (int q = 0; q < pbit_count(M); q++)
        k.P[q] = static_cast<u8>(cd.symbol(kPbitGroup, (m * 6 + q) * 3 + (same_left ? left->P[q] : 2), original ? original->P[q] : 0));
    return true;
}

// Pass 1 of a block apart from its endpoints. `row` is the block's row segment (entries before i are decoded),
// x0 its first column. A block-match symbol says whether the block repeats one of the kCopyWindow blocks to its
// left; a copied block takes header and endpoints from it here and its indices in pass 2. Other blocks code their
// mode fields and may copy just the indices of a nearby block with the same mode and partition.
// Returns true if the endpoints follow; `match` is then the block of endpoint context 8.
template <class Coder>
BCMIX_HD bool code_header(Coder& cd, const Block* original, Block& k, const Block* row, int i, int x0,
                          const Block* left, const Block* top, RowState& rs, const Block*& match, bool& copied) {
    match = nullptr;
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
        k.mode = s.mode;
        k.part = s.part;
        k.rot = s.rot;
        for (int c = 0; c < 4; c++)
            for (int e = 0; e < 6; e++) k.E[c][e] = s.E[c][e];
        for (int q = 0; q < 6; q++) k.P[q] = s.P[q];
        if (k.mode == kInvalidMode) {
            for (int q = 0; q < 16; q++) k.raw[q] = s.raw[q];
        } else {
            k.copy_source = static_cast<u16>(x0 + i - distance + 1);
            rs.last.put(k.mode, k.part, i);
        }
        rs.index_copy = 0;
        copied = true;
        return false;
    }
    if (!code_mode_fields(cd, original, k, left, top)) {
        rs.index_copy = 0;
        return false;
    }
    match = find_match(k, left, row, rs.last);
    int candidates[kIndexCopyCandidates], n = 0;
    for (int d = 1; d <= kCopyWindow && d <= i && n < kIndexCopyCandidates; d++)
        if (row[i - d].mode == k.mode && row[i - d].part == k.part) candidates[n++] = i - d;
    if (n == 0) {
        const int col = rs.last.get(k.mode, k.part);
        if (col >= 0) candidates[n++] = col;
    }
    int copy = 0;
    if (n) {
        int target = 0;
        if (original)
            for (int q = 0; q < n && !target; q++)
                if (same_indices(*original, row[candidates[q]])) target = q + 1;
        copy = cd.symbol(kIndexCopyGroup, (k.mode * 2 + (n > 1 ? 1 : 0)) * 2 + rs.index_copy, target);
        if (copy > n) copy = n;
        if (copy) k.copy_source = static_cast<u16>(x0 + candidates[copy - 1] + 1);
    }
    rs.last.put(k.mode, k.part, i);
    rs.index_copy = copy ? 1 : 0;
    return true;
}

// Per-block records for pass 2: word 0 = mode | sets << 4 | partition << 8 | copy source << 16; then four palette
// slots (subsets 0-2 of the first index set, slot 3 = second index set) of six words: endpoints 0 and 1 (RGBA,
// one byte per channel), channel mask, palette size - 1 | weight table offset << 8, squared line length, step.
constexpr int kRecordWords = 25;

BCMIX_HD inline void write_records(const Block& k, u32* r) {
    const int m = k.mode;
    if (m == kInvalidMode) {
        r[0] = kInvalidMode;
        return;
    }
    const ModeInfo& M = tables().mode[m];
    int ep8[4][6];
    for (int c = 0; c < 4; c++)
        for (int e = 0; e < 2 * M.subsets; e++) ep8[c][e] = endpoint8(m, c, e, k.E[c][e], k.P);
    const int rot = k.rot & 3, sel = k.rot >> 2;
    bool in_set1[4] = {true, true, true, true}, in_set2[4] = {false, false, false, false};
    if (m == 4 || m == 5) {
        if (m == 4 && sel == 1) {
            in_set1[0] = in_set1[1] = in_set1[2] = false;
            in_set2[0] = in_set2[1] = in_set2[2] = true;
        } else {
            in_set1[3] = false;
            in_set2[3] = true;
        }
    }
    int perm[4] = {0, 1, 2, 3};
    if (rot > 0) {   // the rotation swaps a colour channel with alpha
        const int a = perm[rot - 1];
        perm[rot - 1] = perm[3];
        perm[3] = a;
        bool q = in_set1[rot - 1];
        in_set1[rot - 1] = in_set1[3];
        in_set1[3] = q;
        q = in_set2[rot - 1];
        in_set2[rot - 1] = in_set2[3];
        in_set2[3] = q;
    }
    const int sets = M.index2_bits ? 2 : 1;
    r[0] = static_cast<u32>(m) | (static_cast<u32>(sets) << 4) | (static_cast<u32>(k.part) << 8) |
           (static_cast<u32>(k.copy_source) << 16);
    for (int which = 0; which < sets; which++) {
        const bool* mask = which == 0 ? in_set1 : in_set2;
        const int bits = which == 0 ? M.index_bits : M.index2_bits, levels = 1 << bits;
        const int weight_offset = bits == 2 ? 0 : (bits == 3 ? 4 : 12);
        const u32 channel_mask = (mask[0] ? 0xffu : 0) | (mask[1] ? 0xff00u : 0) | (mask[2] ? 0xff0000u : 0) |
                                 (mask[3] ? 0xff000000u : 0);
        for (int s = 0; s < (which == 0 ? M.subsets : 1); s++) {
            u32* slot = r + 1 + 6 * (which ? 3 : s);
            u32 e0 = 0, e1 = 0;
            int length2 = 0;
            for (int c = 0; c < 4; c++) {
                const int v0 = ep8[perm[c]][2 * s], v1 = ep8[perm[c]][2 * s + 1];
                e0 |= static_cast<u32>(v0) << (8 * c);
                e1 |= static_cast<u32>(v1) << (8 * c);
                if (mask[c]) length2 += (v1 - v0) * (v1 - v0);
            }
            slot[0] = e0;
            slot[1] = e1;
            slot[2] = channel_mask;
            slot[3] = static_cast<u32>(levels - 1) | (static_cast<u32>(weight_offset) << 8);
            slot[4] = static_cast<u32>(length2);
            slot[5] = static_cast<u32>(length2 / ((levels - 1) * (levels - 1)) + 1);
        }
    }
}

// Pass 2 for texel (x, y): codes its indices with the context (mode, anchor, predicted index, confidence) and
// returns the decoded pixel (byte c = channel c). pa / pb / pc are the left / top / top-left pixels.
template <class Coder>
BCMIX_HD u32 code_texel(Coder& cd, const u32* records, Block* blocks, int bw, int x, int y, u32 pa, u32 pb, u32 pc,
                        bool has_left, bool has_top) {
    const std::size_t gb = static_cast<std::size_t>(y >> 2) * bw + (x >> 2);
    const u32* r = records + gb * kRecordWords;
    const int m = r[0] & 15;
    if (m == kInvalidMode) return 0;
    const int sets = (r[0] >> 4) & 3, part = (r[0] >> 8) & 63, copy_source = static_cast<int>(r[0] >> 16);
    const int t = (y & 3) * 4 + (x & 3);
    int pred[4];
    for (int c = 0; c < 4; c++) {
        const int a = (pa >> (8 * c)) & 255, b = (pb >> (8 * c)) & 255, d = (pc >> (8 * c)) & 255;
        pred[c] = (has_left && has_top) ? mixer::med3(a, b, d) : (has_left ? a : (has_top ? b : 128));
    }
    Block& k = blocks[gb];
    const Block* source = copy_source ? &blocks[static_cast<std::size_t>(y >> 2) * bw + (copy_source - 1)] : nullptr;
    u32 pixel = 0;
    for (int which = 0; which < sets; which++) {
        const int subset = which == 0 ? subset_of(m, part, t) : 0;
        const int anchor = which == 0 ? ((tables().anchor_mask[m][part] >> t) & 1) : (t == 0);
        const u32* slot = r + 1 + 6 * (which ? 3 : subset);
        const u32 e0 = slot[0], e1 = slot[1], mask = slot[2];
        const int top_level = slot[3] & 15, weight_offset = (slot[3] >> 8) & 255;
        const int length2 = static_cast<int>(slot[4]), step = static_cast<int>(slot[5]);
        int c0[4], c1[4], used[4];
        for (int c = 0; c < 4; c++) {
            c0[c] = (e0 >> (8 * c)) & 255;
            c1[c] = (e1 >> (8 * c)) & 255;
            used[c] = (mask >> (8 * c)) & 1;
        }
        int predicted = 0, confidence = 0;
        if (length2) {   // project the prediction onto the palette line
            int dot = 0;
            for (int c = 0; c < 4; c++) dot += (pred[c] - c0[c]) * (c1[c] - c0[c]) * used[c];
            const i64 num = static_cast<i64>(dot) * top_level * 2 + length2;
            const int q = num <= 0 ? 0 : static_cast<int>(num / (2 * static_cast<i64>(length2)));
            predicted = q > top_level ? top_level : q;
            const int w = tables().weight[weight_offset + predicted];
            int dist = 0;
            for (int c = 0; c < 4; c++) {
                const int entry = ((64 - w) * c0[c] + w * c1[c] + 32) >> 6;
                const int dd = (pred[c] - entry) * used[c];
                dist += dd * dd;
            }
            confidence = dist * 16 <= step ? 0 : (dist * 2 <= step ? 1 : 2);
        }
        if (anchor) {
            const int half = ((top_level + 1) >> 1) - 1;
            predicted = predicted < half ? predicted : half;
        }
        u8* indices = which == 0 ? k.I1 : k.I2;
        int s;
        if (source) s = which == 0 ? source->I1[t] : source->I2[t];
        else s = cd.index(which, ((m * 2 + anchor) * 16 + predicted) * 3 + confidence, indices[t]);
        indices[t] = static_cast<u8>(s);
        const int w = tables().weight[weight_offset + s];
        u32 colour = 0;
        for (int c = 0; c < 4; c++) colour |= static_cast<u32>(((64 - w) * c0[c] + w * c1[c] + 32) >> 6) << (8 * c);
        pixel = (pixel & ~mask) | (colour & mask);
    }
    return pixel;
}

}  // namespace bcmix::bc7
