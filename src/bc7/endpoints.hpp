// SPDX-License-Identifier: MIT
// The BC7 endpoint model. Values are coded subset by subset, endpoint by endpoint, channel by channel, each bit by
// bit (most significant first) with a logistic mix of four hashed contexts:
//   0  the best of eight candidate predictions (trained ranking), quantized, with its error bucket and the type
//      of the neighbourhood;
//   3  the other channels of this endpoint;
//   7  a hash of the earlier values of the subset;
//   8  the same value in the match block (left block or the row's last block with the same mode and partition)
//      and whether all earlier values matched it.
// A lane codes one block. In GPU lockstep all lanes of a warp read (predict and code one bit), then all add their
// updates; the CPU encoder and decoder follow the same order.
#pragma once

#include "bc7/format.hpp"
#include "mixer.hpp"

namespace bcmix::bc7 {

constexpr int kEndpointContexts = 4;
constexpr int kWeightSets = kModes * 4 * 2 * mixer::kMaxValueBits;   // mode, channel, endpoint parity, bit
constexpr int kSelectorContexts = kModes * 8 * 4;                     // mode, channel and parity, neighbourhood
constexpr int kCandidates = 8;

BCMIX_HD inline int quantize(int v8, int bits, int extra_bit) {
    v8 = v8 < 0 ? 0 : (v8 > 255 ? 255 : v8);
    return ((v8 * ((1 << (bits + extra_bit)) - 1) + 127) / 255) >> extra_bit;
}

struct EndpointLane {
    Block* k;
    const Block* match;      // block of context 8 (may be nullptr)
    const Block* original;   // encoder: the block being coded; decoder: nullptr
    int mode, channels, neighbourhood;
    bool have_prediction, match_ok, match_equal, swap;
    int s8[3][4][2];         // spatial prediction per subset, channel and endpoint, 8-bit
    int v8[4][6];            // values coded so far, 8-bit
    i64 subset_hash;
    int value, values;       // value index / number of values
    int channel, endpoint, selector;
    int candidate[kCandidates];
    bool candidate_valid[kCandidates];
    using BitCoder = mixer::ValueCoder<kEndpointContexts>;
    BitCoder coder;

    BCMIX_HD bool more() const { return value < values; }

    // Block setup. Mode, partition and p-bits of k are known; left / top / top-left may be nullptr.
    BCMIX_HD void begin(Block& block, const Block* left, const Block* top, const Block* top_left,
                        const Block* match_block, const Block* original_block) {
        k = &block;
        match = match_block;
        original = original_block;
        const int m = block.mode, pt = block.part;
        mode = m;
        const ModeInfo& M = tables().mode[m];
        const int mode_left = left ? left->mode : kInvalidMode, mode_top = top ? top->mode : kInvalidMode;
        int ok = 0, same = 0;
        if (left && mode_left != kInvalidMode) {
            ok |= 1;
            if (mode_left == m && left->part == pt) same |= 1;
        }
        if (top && mode_top != kInvalidMode) {
            ok |= 2;
            if (mode_top == m && top->part == pt) same |= 2;
        }
        const bool tl_ok = top_left && top_left->mode != kInvalidMode;
        for (int s = 0; s < M.subsets; s++) {
            const int t0 = first_texel(m, pt, s);
            const int s_left = (ok & 1) ? subset_of(mode_left, left->part, (t0 >> 2) * 4 + 3) : 0;
            const int s_top = (ok & 2) ? subset_of(mode_top, top->part, 12 + (t0 & 3)) : 0;
            const int s_tl = tl_ok ? subset_of(top_left->mode, top_left->part, 15) : 0;
            for (int c = 0; c < 4; c++)
                for (int e01 = 0; e01 < 2; e01++) {
                    const int a = (ok & 1) ? endpoint8(mode_left, c, 2 * s_left + e01, left->E[c][2 * s_left + e01], left->P) : 0;
                    const int b = (ok & 2) ? endpoint8(mode_top, c, 2 * s_top + e01, top->E[c][2 * s_top + e01], top->P) : 0;
                    int v = 0;
                    if (ok == 3 && tl_ok)
                        v = mixer::med3(a, b, endpoint8(top_left->mode, c, 2 * s_tl + e01, top_left->E[c][2 * s_tl + e01], top_left->P));
                    else if (ok & 1) v = a;
                    else if (ok & 2) v = b;
                    s8[s][c][e01] = v;
                }
        }
        neighbourhood = ok == 0 ? 3 : (same == 3 ? 0 : (same ? 1 : 2));
        channels = (M.alpha_bits > 0 || m >= 6) ? 4 : 3;
        values = M.subsets * 2 * channels;
        have_prediction = ok > 0;
        match_ok = match != nullptr;
        match_equal = match_ok;
        subset_hash = 0;
        swap = false;
        value = 0;
        coder.bit_index = -1;
        coder.pending = false;
    }

    // Start of a value: candidates, prediction and context hashes.
    BCMIX_HD void start_value(const mixer::State& S) {
        const int m = mode, nch = channels;
        const int s = value / (2 * nch), e01 = (value / nch) & 1, c = value % nch, e = 2 * s + e01;
        channel = c;
        endpoint = e;
        if (e01 == 0 && c == 0) {
            swap = false;
            subset_hash = m * 7 + 1;
        }
        if (e01 == 1 && c == 0 && have_prediction) {   // is the endpoint order the neighbours' order?
            int d0 = 0, d1 = 0;
            for (int q = 0; q < nch; q++) {
                d0 += abs(v8[q][2 * s] - s8[s][q][0]);
                d1 += abs(v8[q][2 * s] - s8[s][q][1]);
            }
            swap = d1 < d0;
        }
        const int w = channel_bits(m, c);
        for (int q = 0; q < kCandidates; q++) candidate_valid[q] = false;
        const int ee = swap ? 1 - e01 : e01;
        const int sp = s8[s][c][ee];
        auto add_candidate = [&](int q, int v) {
            candidate[q] = v;
            candidate_valid[q] = true;
        };
        if (have_prediction) {
            add_candidate(0, sp);
            if (c >= 1 && c < 3) add_candidate(1, sp + (v8[c - 1][e] - s8[s][c - 1][ee]));
            if (e01 == 1) add_candidate(3, v8[c][e - 1] + (sp - s8[s][c][1 - ee]));
        }
        if (c >= 1 && c < 3) {
            add_candidate(4, v8[c - 1][e]);
            if (e01 == 1) add_candidate(2, v8[c][e - 1] + (v8[c - 1][e] - v8[c - 1][e - 1]));
        }
        if (e01 == 1) add_candidate(5, v8[c][e - 1]);
        if (e01 == 0 && s > 0) add_candidate(6, v8[c][e - 2]);
        if (c == 3) add_candidate(7, 255);

        selector = ((m * 8) + (c * 2 + e01)) * 4 + neighbourhood;
        int best = -1, bucket = 3;
        const u8* order = S.rank + selector * kCandidates;
        for (int q = 0; q < kCandidates; q++)
            if (candidate_valid[order[q]]) {
                best = order[q];
                break;
            }
        if (best >= 0) bucket = S.rank[kSelectorContexts * kCandidates + selector * kCandidates + best];
        const int pred = quantize(best >= 0 ? candidate[best] : 128, w, has_pbit(m, c));
        const int weight_base = (m * 4 + c) * 2 + e01;
        const i64 k0 = weight_base * 64 + w;
        coder.context[0] = mixer::hash(mixer::hash(mixer::hash(k0, 1), pred), neighbourhood * 4 + bucket);
        if (c >= 1 && c < 3)
            coder.context[1] = mixer::hash(mixer::hash(mixer::hash(k0, 4), v8[c - 1][e]), c >= 2 ? (v8[c - 2][e] >> 2) : -1);
        else
            coder.context[1] = mixer::hash(mixer::hash(k0, 4), e01 == 1 ? v8[c][e - 1] : (c == 3 ? v8[2][e] : -1));
        coder.context[2] = mixer::hash(mixer::hash(k0, 8), subset_hash);
        coder.context[3] = mixer::hash(mixer::hash(mixer::hash(k0, 9), match_ok ? match->E[c][e] : -1),
                                       (match_equal ? 1 : 0) + (match_ok ? 2 : 0));
        coder.start(w, weight_base);
    }

    // Read phase: predict and code this lane's next bit; the shared state is only read.
    template <class Coder>
    BCMIX_HD void read(Coder& cd, const mixer::State& S, const mixer::Lut& lut) {
        if (coder.idle()) start_value(S);
        coder.read(cd, S, lut, original ? original->E[channel][endpoint] : 0);
    }

    // Update phase: add this lane's updates for the bit it coded, then advance.
    BCMIX_HD void update(const mixer::State& S) {
        if (!coder.update(S)) return;
        const int v = coder.value();
        k->E[channel][endpoint] = static_cast<u8>(v);
        if (match_ok) match_equal = match_equal && v == match->E[channel][endpoint];
        subset_hash = mixer::hash(subset_hash, v);
        const int v8_now = endpoint8(mode, channel, endpoint, v, k->P);
        v8[channel][endpoint] = v8_now;
#if !defined(__CUDA_ARCH__)
        if (S.selector_stats)
            for (int q = 0; q < kCandidates; q++)
                if (candidate_valid[q]) {
                    S.selector_stats[selector * kCandidates + q] += static_cast<i64>(abs(candidate[q] - v8_now)) * mixer::kErrorUnit;
                    S.selector_stats[kSelectorContexts * kCandidates + selector * kCandidates + q] += 1;
                }
#endif
        value++;
    }
};

}  // namespace bcmix::bc7
