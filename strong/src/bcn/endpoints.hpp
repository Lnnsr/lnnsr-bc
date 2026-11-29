// SPDX-License-Identifier: MIT
// The endpoint model of BC1 / BC4 / BC5: the BC7 model (bc7/endpoints.hpp) for blocks with one subset and 1-3
// channels, with 48 weight sets. Values are coded endpoint by endpoint, channel by channel; the match block of
// context 8 is always the left block.
#pragma once

#include "bcn/format.hpp"
#include "mixer.hpp"

namespace bcmix::bcn {

constexpr int kEndpointContexts = 4;
constexpr int kValueKinds = 3 * 2;                                // channel, endpoint
constexpr int kWeightSets = kValueKinds * mixer::kMaxValueBits;   // channel, endpoint, bit
constexpr int kSelectorContexts = kValueKinds * 4;                // channel, endpoint, neighbourhood
constexpr int kCandidates = 8;

BCMIX_HD inline int quantize(int v8, int bits) {
    v8 = v8 < 0 ? 0 : (v8 > 255 ? 255 : v8);
    return (v8 * ((1 << bits) - 1) + 127) / 255;
}

struct EndpointLane {
    Block* k;
    const Block* left;
    const Block* original;   // encoder: the block being coded; decoder: nullptr
    int format, channel_count, neighbourhood;
    bool have_prediction, left_ok, left_equal, swap;
    int s8[3][2], v8[3][2];  // spatial prediction and values coded so far, 8-bit
    i64 block_hash;
    int value, values;
    int channel, endpoint, selector;
    int candidate[kCandidates];
    bool candidate_valid[kCandidates];
    using BitCoder = mixer::ValueCoder<kEndpointContexts>;
    BitCoder coder;

    BCMIX_HD bool more() const { return value < values; }

    BCMIX_HD void begin(Block& block, const Block* l, const Block* top, const Block* top_left, int f,
                        const Block* original_block) {
        k = &block;
        left = l;
        original = original_block;
        format = f;
        channel_count = channels(f);
        const int ok = (l ? 1 : 0) | (top ? 2 : 0);
        for (int c = 0; c < channel_count; c++)
            for (int e = 0; e < 2; e++) {
                const int a = l ? expand(f, c, l->E[c][e]) : 0, b = top ? expand(f, c, top->E[c][e]) : 0;
                int v = 0;
                if (ok == 3 && top_left) v = mixer::med3(a, b, expand(f, c, top_left->E[c][e]));
                else if (ok & 1) v = a;
                else if (ok & 2) v = b;
                s8[c][e] = v;
            }
        neighbourhood = ok == 0 ? 3 : (ok == 3 ? 0 : (ok == 1 ? 1 : 2));
        values = 2 * channel_count;
        have_prediction = ok > 0;
        left_ok = l != nullptr;
        left_equal = left_ok;
        block_hash = 0;
        swap = false;
        value = 0;
        coder.bit_index = -1;
        coder.pending = false;
    }

    BCMIX_HD void start_value(const mixer::State& S) {
        const int nch = channel_count, f = format;
        const int e = value / nch, c = value % nch;
        channel = c;
        endpoint = e;
        if (e == 0 && c == 0) {
            swap = false;
            block_hash = f * 7 + 1;
        }
        if (e == 1 && c == 0 && have_prediction) {   // is the endpoint order the neighbours' order?
            int d0 = 0, d1 = 0;
            for (int q = 0; q < nch; q++) {
                d0 += abs(v8[q][0] - s8[q][0]);
                d1 += abs(v8[q][0] - s8[q][1]);
            }
            swap = d1 < d0;
        }
        const int w = channel_bits(f, c);
        for (int q = 0; q < kCandidates; q++) candidate_valid[q] = false;
        const int ee = swap ? 1 - e : e;
        const int sp = s8[c][ee];
        auto add_candidate = [&](int q, int v) {
            candidate[q] = v;
            candidate_valid[q] = true;
        };
        if (have_prediction) {
            add_candidate(0, sp);
            if (c >= 1) add_candidate(1, sp + (v8[c - 1][e] - s8[c - 1][ee]));
            if (e == 1) add_candidate(3, v8[c][e - 1] + (sp - s8[c][1 - ee]));
        }
        if (c >= 1) {
            add_candidate(4, v8[c - 1][e]);
            if (e == 1) add_candidate(2, v8[c][e - 1] + (v8[c - 1][e] - v8[c - 1][e - 1]));
        }
        if (e == 1) add_candidate(5, v8[c][e - 1]);

        const int weight_base = c * 2 + e;
        selector = weight_base * 4 + neighbourhood;
        int best = -1, bucket = 3;
        const u8* order = S.rank + selector * kCandidates;
        for (int q = 0; q < kCandidates; q++)
            if (candidate_valid[order[q]]) {
                best = order[q];
                break;
            }
        if (best >= 0) bucket = S.rank[kSelectorContexts * kCandidates + selector * kCandidates + best];
        const int pred = quantize(best >= 0 ? candidate[best] : 128, w);
        const i64 k0 = (f * 8 + weight_base) * 64 + w;
        coder.context[0] = mixer::hash(mixer::hash(mixer::hash(k0, 1), pred), neighbourhood * 4 + bucket);
        if (c >= 1)
            coder.context[1] = mixer::hash(mixer::hash(mixer::hash(k0, 4), v8[c - 1][e]), c >= 2 ? (v8[c - 2][e] >> 2) : -1);
        else
            coder.context[1] = mixer::hash(mixer::hash(k0, 4), e == 1 ? v8[c][e - 1] : -1);
        coder.context[2] = mixer::hash(mixer::hash(k0, 8), block_hash);
        coder.context[3] = mixer::hash(mixer::hash(mixer::hash(k0, 9), left_ok ? left->E[c][e] : -1),
                                       (left_equal ? 1 : 0) + (left_ok ? 2 : 0));
        coder.start(w, weight_base);
    }

    template <class Coder>
    BCMIX_HD void read(Coder& cd, const mixer::State& S, const mixer::Lut& lut) {
        if (coder.idle()) start_value(S);
        coder.read(cd, S, lut, original ? original->E[channel][endpoint] : 0);
    }

    BCMIX_HD void update(const mixer::State& S) {
        if (!coder.update(S)) return;
        const int v = coder.value();
        k->E[channel][endpoint] = static_cast<u8>(v);
        if (left_ok) left_equal = left_equal && v == left->E[channel][endpoint];
        block_hash = mixer::hash(block_hash, v);
        const int v8_now = expand(format, channel, v);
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

}  // namespace bcmix::bcn
