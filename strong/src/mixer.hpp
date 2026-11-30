// SPDX-License-Identifier: MIT
// Building blocks of the endpoint models: a logistic mix of hashed context models, decodable in GPU lockstep.
//
// Every context reads two tables: an adaptive table of the band (bit counts, starts empty) and a static table of
// the trained model (stretched probabilities). The mixer adds the stretched inputs with weights learned per band.
// All updates are integer additions, which commute, so the lanes of a band may apply them in any order and every
// decoder still computes the same state. Arithmetic is reproducible on CPU and GPU: integer maths, one correctly
// rounded float division and fixed lookup tables.
#pragma once

#include <cfloat>
#include <cstdlib>

#include "common.hpp"

#if !defined(__CUDA_ARCH__)
static_assert(FLT_EVAL_METHOD == 0, "float arithmetic must not use excess precision (on 32-bit x86, use SSE)");
#endif

namespace bcmix::mixer {

#include "mixer_luts.inc"

constexpr int kAdaptiveBits = 16;   // per-band table: 2^16 slots per context
constexpr int kStaticBits = 20;     // trained table: 2^20 slots per context
constexpr int kAdaptiveSlots = 1 << kAdaptiveBits;
constexpr int kStaticSlots = 1 << kStaticBits;
constexpr int kLearningRate = 8;    // weight step = (error * input * rate) >> 14
constexpr int kWeightSkip = 256;    // no weight update when |error| <= 256 / 4096
constexpr int kCountSkip = 64;      // no count update when |error| <= 64 / 4096
constexpr int kWeightInit = 19661;  // 0.3 in 16.16 fixed point
constexpr int kMaxValueBits = 8;    // values are at most 8 bits wide: one weight set per bit position

using Count = u32;   // n0 in the low 16 bits, n1 in the high 16 bits (an n0 overflow carries into n1, everywhere)

// Model state seen by the lanes of one band.
struct State {
    Count* counts;             // contexts * kAdaptiveSlots, starts at zero
    int* weights;              // weight sets * inputs, starts at kWeightInit
    const i16* static_table;   // contexts * kStaticSlots (stretched probabilities); nullptr while training
    const u8* rank;            // per selector context: candidate order, then each candidate's error bucket
    u64* static_counts;        // training: counts for the static table (n0 low, n1 high 32 bits), else nullptr
    i64* selector_stats;       // training: per selector context and candidate, error sums then counts
};

struct Lut {
    const i16* stretch;   // stretch[p], p in 1/4096
    const i16* squash;    // squash[d + 2048]
};

// Hashes are computed in unsigned arithmetic; `>>` on the signed result is arithmetic, as the format requires.
BCMIX_HD inline i64 hash(i64 h, i64 x) {
    h = static_cast<i64>(static_cast<u64>(h ^ x) * 0x9E3779B97F4A7C15ull);
    return h ^ (h >> 31);
}

// Slot of context value `context` at bit-tree node `node`; the adaptive and static tables use its low bits.
BCMIX_HD inline u64 slot_hash(i64 context, int node) {
    const i64 h = static_cast<i64>((static_cast<u64>(context) + static_cast<u64>(node)) * 0x2545F4914F6CDD1Dull);
    return static_cast<u64>(h ^ (h >> 29));
}

BCMIX_HD inline int med3(int a, int b, int c) {
    const int hi = a > b ? a : b, lo = a < b ? a : b;
    return c >= hi ? lo : (c <= lo ? hi : a + b - c);
}

#if defined(__CUDA_ARCH__)
// Counts are updated by other lanes with atomics: read through L2, bypassing the non-coherent L1.
__device__ inline Count load_count(const Count* p) { return __ldcg(reinterpret_cast<const unsigned int*>(p)); }
__device__ inline i16 load_static(const i16* p) { return __ldg(p); }
__device__ inline float divide(float a, float b) { return __fdiv_rn(a, b); }
__device__ inline void add(Count* p, u32 v) { atomicAdd(reinterpret_cast<unsigned int*>(p), v); }
__device__ inline void add(int* p, int v) { atomicAdd(p, v); }
#else
inline Count load_count(const Count* p) { return *p; }
inline i16 load_static(const i16* p) { return *p; }
inline float divide(float a, float b) { return a / b; }
inline void add(Count* p, u32 v) { *p += v; }
inline void add(int* p, int v) { *p = static_cast<int>(static_cast<u32>(*p) + static_cast<u32>(v)); }   // wraps as atomicAdd
#endif

// P(1) in 1/4096 from bit counts: (n1 + 0.4) / (n + 0.8), evaluated as (5 n1 + 2) / (5 n + 4).
BCMIX_HD inline int count_probability(Count c) {
    const u32 n0 = c & 0xffff, n1 = c >> 16;
    const int p = static_cast<int>(divide(static_cast<float>(5 * n1 + 2), static_cast<float>(5 * (n0 + n1) + 4)) * 4096.0f);
    return p < 1 ? 1 : (p > 4095 ? 4095 : p);
}

// The same probability with integer arithmetic only, for decoders on APIs whose float division is not correctly
// rounded (Direct3D and Vulkan allow 2.5 ULP). With a = 5 n1 + 2 and b = 5 (n0 + n1) + 4, 0 < a < b < 2^24. Find s
// with a 2^s < b <= a 2^(s+1), so that a/b lies in [2^-(s+1), 2^-s); the float nearest to a/b is then m 2^-(24+s),
// m = a 2^(24+s) / b rounded half to even (m = 2^24 when the rounding carries, which is exact too). Multiplying by
// 4096 is exact, so trunc(4096 q) = m >> (12 + s). Equal to count_probability for all 2^32 counts
// (tools/probability_check.cpp checks every one); the decoders keep using count_probability.
BCMIX_HD inline int count_probability_integer(Count c) {
    const u64 n0 = c & 0xffff, n1 = c >> 16;
    const u64 a = 5 * n1 + 2, b = 5 * (n0 + n1) + 4;
    int s = 0;
    while ((a << (s + 1)) < b) s++;
    const u64 num = a << (24 + s);   // < 2 b 2^24 < 2^45
    u64 m = num / b;
    const u64 r = num - m * b;
    if (2 * r > b || (2 * r == b && (m & 1))) m++;
    const int p = static_cast<int>(m >> (12 + s));
    return p < 1 ? 1 : (p > 4095 ? 4095 : p);
}

BCMIX_HD inline int clamp_logit(i64 dot) {
    const int d = static_cast<int>(dot >> 16);
    return d < -2047 ? -2047 : (d > 2047 ? 2047 : d);
}

// Codes one value of `width` bits of a lane, most significant bit first. Each bit's probability mixes the
// kContexts contexts the caller has set; weight set `weight_base * kMaxValueBits + bit position` mixes them.
// In lockstep, every lane calls read() (code a bit; the shared state is only read), then every lane calls
// update() (add this lane's updates); update() returns true when the value is complete.
template <int kContexts>
struct ValueCoder {
    static constexpr int kInputs = 2 * kContexts;   // adaptive and static probability of every context

    i64 context[kContexts];
    int weight_base, width, node, bit_index = -1;
    u32 slot[kContexts], static_slot[kContexts];
    int input[kInputs];
    int coded_bit, error;
    bool pending = false;

    BCMIX_HD bool idle() const { return bit_index < 0; }
    BCMIX_HD void start(int bits, int weights) {
        width = bits;
        weight_base = weights;
        bit_index = bits - 1;
        node = 1;
    }
    BCMIX_HD int value() const { return node - (1 << width); }

    // `target`: the value being encoded (ignored when decoding).
    template <class Coder>
    BCMIX_HD void read(Coder& cd, const State& S, const Lut& lut, int target) {
        const int* w = S.weights + (weight_base * kMaxValueBits + bit_index) * kInputs;
        i64 dot = 0;
        for (int j = 0; j < kContexts; j++) {
            const u64 h = slot_hash(context[j], node);
            slot[j] = static_cast<u32>(h & (kAdaptiveSlots - 1));
            static_slot[j] = static_cast<u32>(h & (kStaticSlots - 1));
            input[j] = lut.stretch[count_probability(load_count(S.counts + j * kAdaptiveSlots + slot[j]))];
            input[kContexts + j] =
                S.static_table ? load_static(S.static_table + static_cast<std::size_t>(j) * kStaticSlots + static_slot[j]) : 0;
        }
        for (int j = 0; j < kInputs; j++) dot += static_cast<i64>(w[j]) * input[j];
        const int p1 = lut.squash[clamp_logit(dot) + 2048];
        coded_bit = cd.bit(p1, (target >> bit_index) & 1);
        error = (coded_bit << 12) - p1;
        pending = true;
    }

    BCMIX_HD bool update(const State& S) {
        if (!pending) return false;
        pending = false;
        if (error > kCountSkip || error < -kCountSkip) {
            const u32 inc = coded_bit ? 0x10000u : 1u;
            for (int j = 0; j < kContexts; j++) add(S.counts + j * kAdaptiveSlots + slot[j], inc);
        }
#if !defined(__CUDA_ARCH__)
        if (S.static_counts)
            for (int j = 0; j < kContexts; j++)
                S.static_counts[static_cast<std::size_t>(j) * kStaticSlots + static_slot[j]] += coded_bit ? (1ull << 32) : 1;
#endif
        if (error > kWeightSkip || error < -kWeightSkip) {
            int* w = S.weights + (weight_base * kMaxValueBits + bit_index) * kInputs;
            for (int j = 0; j < kInputs; j++) {
                const int dw = (error * input[j] * kLearningRate) >> 14;
                if (dw) add(w + j, dw);
            }
        }
        node = node * 2 + coded_bit;
        return --bit_index < 0;
    }
};

constexpr int kErrorUnit = 16;   // candidate errors are summed in 1/16 steps

// Frozen candidate selection, from training statistics (`stats`: error sums, then counts, per selector context
// and candidate). Writes, per selector context, the candidates ordered by mean error (ties: lower index first),
// then after all contexts each candidate's error bucket (0-3).
void rank_candidates(const i64* stats, int selector_contexts, int candidates, u8* rank);

BCMIX_HD inline int error_bucket(i64 sum, i64 n) {
    return sum < 2 * kErrorUnit * n ? 0 : (sum < 6 * kErrorUnit * n ? 1 : (sum < 16 * kErrorUnit * n ? 2 : 3));
}

}  // namespace bcmix::mixer
