// SPDX-License-Identifier: MIT
// The two codecs behind one interface, and the coders that run the shared model code.
//
// A codec (Bc7Codec, BcnCodec) bundles a block layout, an endpoint model and the header / index models. The
// drivers (passes.hpp on the CPU, gpu_decoder.cu) are templates over it. A coder decides what the model code does with a
// symbol: count it, encode it or decode it. Its interface:
//   pass 1: symbol(group, context, value), bit(p1, value), raw(bits, value)
//   pass 2: index(set, context, value)
// Each returns the symbol's value (when encoding or counting: `value` itself).
#pragma once

#include <vector>

#include "bc7/model.hpp"
#include "bcn/model.hpp"
#include "rans.hpp"
#include "tables.hpp"

namespace bcmix {

struct Bc7Codec {
    using Block = bc7::Block;
    using Lane = bc7::EndpointLane;
    using RowState = bc7::RowState;
    static constexpr int kHeaderWords = bc7::kHeaderBytes / 4;
    static constexpr int kRecordWords = bc7::kRecordWords;
    static constexpr int kEndpointContexts = bc7::kEndpointContexts;
    static constexpr int kWeightWords = bc7::kWeightSets * Lane::BitCoder::kInputs;
    static constexpr int kRankBytes = 2 * bc7::kSelectorContexts * bc7::kCandidates;
    static constexpr int kSelectorContexts = bc7::kSelectorContexts;
    static constexpr int kCandidates = bc7::kCandidates;

    Format format() const { return Format::BC7; }
    std::size_t block_bytes() const { return 16; }
    std::vector<TableSpec> pass1_specs() const { return bc7::pass1_specs(); }
    std::vector<TableSpec> pass2_specs() const { return bc7::pass2_specs(); }
    void parse(const u8* src, Block& b) const { bc7::parse(src, b); }
    BCMIX_HD void serialize(const Block& b, u8* dst) const { bc7::serialize(b, dst); }

    template <class Coder>
    BCMIX_HD bool code_header(Coder& cd, const Block* original, Block& k, const Block* row, int i, int x0,
                              const Block* left, const Block* top, RowState& rs, const Block*& match,
                              bool& copied) const {
        return bc7::code_header(cd, original, k, row, i, x0, left, top, rs, match, copied);
    }
    BCMIX_HD void begin(Lane& lane, Block& k, const Block* left, const Block* top, const Block* top_left,
                        const Block* match, const Block* original) const {
        lane.begin(k, left, top, top_left, match, original);
    }
    BCMIX_HD void write_records(const Block& k, u32* r) const { bc7::write_records(k, r); }
    template <class Coder>
    BCMIX_HD u32 code_texel(Coder& cd, const u32* records, Block* blocks, int bw, int x, int y, u32 pa, u32 pb,
                            u32 pc, bool has_left, bool has_top) const {
        return bc7::code_texel(cd, records, blocks, bw, x, y, pa, pb, pc, has_left, has_top);
    }

    // Training codes the endpoints of every block except reserved-mode ones, in raster order over whole rows and
    // without copies; the match block of endpoint context 8 is chosen by the same rule as in code_header.
    bool has_endpoints(const Block& k) const { return k.mode != bc7::kInvalidMode; }
    const Block* training_match(RowState& rs, const Block& k, const Block* row, int column,
                                const Block* left) const {
        const Block* match = bc7::find_match(k, left, row, rs.last);
        rs.last.put(k.mode, k.part, column);
        return match;
    }
};

struct BcnCodec {
    using Block = bcn::Block;
    using Lane = bcn::EndpointLane;
    using RowState = bcn::RowState;
    static constexpr int kHeaderWords = bcn::kHeaderBytes / 4;
    static constexpr int kRecordWords = bcn::kRecordWords;
    static constexpr int kEndpointContexts = bcn::kEndpointContexts;
    static constexpr int kWeightWords = bcn::kWeightSets * Lane::BitCoder::kInputs;
    static constexpr int kRankBytes = 2 * bcn::kSelectorContexts * bcn::kCandidates;
    static constexpr int kSelectorContexts = bcn::kSelectorContexts;
    static constexpr int kCandidates = bcn::kCandidates;

    int f;   // format code: 1, 4 or 5

    Format format() const { return static_cast<Format>(f); }
    std::size_t block_bytes() const { return f == 5 ? 16 : 8; }
    std::vector<TableSpec> pass1_specs() const { return bcn::pass1_specs(); }
    std::vector<TableSpec> pass2_specs() const { return bcn::pass2_specs(f); }
    void parse(const u8* src, Block& b) const { bcn::parse(f, src, b); }
    BCMIX_HD void serialize(const Block& b, u8* dst) const { bcn::serialize(f, b, dst); }

    template <class Coder>
    BCMIX_HD bool code_header(Coder& cd, const Block* original, Block& k, const Block* row, int i, int x0,
                              const Block*, const Block*, RowState& rs, const Block*& match, bool& copied) const {
        match = nullptr;
        return bcn::code_header(cd, original, k, row, i, x0, rs, copied);
    }
    BCMIX_HD void begin(Lane& lane, Block& k, const Block* left, const Block* top, const Block* top_left,
                        const Block*, const Block* original) const {
        lane.begin(k, left, top, top_left, f, original);
    }
    BCMIX_HD void write_records(const Block& k, u32* r) const { bcn::write_records(f, k, r); }
    template <class Coder>
    BCMIX_HD u32 code_texel(Coder& cd, const u32* records, Block* blocks, int bw, int x, int y, u32 pa, u32 pb,
                            u32 pc, bool has_left, bool has_top) const {
        return bcn::code_texel(cd, f, records, blocks, bw, x, y, pa, pb, pc, has_left, has_top);
    }

    bool has_endpoints(const Block&) const { return true; }
    const Block* training_match(RowState&, const Block&, const Block*, int, const Block*) const { return nullptr; }
};

// ------------------------------------------------------------------------------------------------ host coders

// Counts the table-coded symbols of pass 1 or pass 2.
struct SymbolCounter {
    TableCounts* counts;
    int symbol(int g, int context, int v) {
        counts->add(g, context, v);
        return v;
    }
    int bit(int, int v) { return v; }
    int raw(int, int v) { return v; }
    int index(int set, int context, int v) {
        counts->add(set, context, v);
        return v;
    }
};

// Pass-1 encoder of one stream.
struct SymbolEncoder {
    rans::ByteEncoder* out;
    const TableFreqs* tables;
    const std::vector<std::vector<u16>>* starts;
    int symbol(int g, int context, int v) {
        const std::size_t i = static_cast<std::size_t>(context) * tables->specs[g].alphabet + v;
        out->put((*starts)[g][i], tables->freqs[g][i], rans::kScale1);
        return v;
    }
    int bit(int p1, int v) {
        out->put_bit(p1, v);
        return v;
    }
    int raw(int bits, int v) {
        out->put(static_cast<u32>(v), 1, bits);
        return v;
    }
};

// Pass-2 encoder of one stream.
struct IndexEncoder {
    rans::WordEncoder* out;
    const TableFreqs* tables;
    const std::vector<std::vector<u16>>* starts;
    int index(int set, int context, int v) {
        const std::size_t i = static_cast<std::size_t>(context) * tables->specs[set].alphabet + v;
        out->put((static_cast<u32>(tables->freqs[set][i]) << 16) | (*starts)[set][i]);
        return v;
    }
};

// Endpoint-model training: the coded bits are the original ones.
struct TrainingCoder {
    int bit(int, int v) { return v; }
};

// ---------------------------------------------------------------------------------- decoders (CPU and GPU)

#if defined(__CUDA_ARCH__)
__device__ inline u32 load_word(const u32* p) { return __ldg(p); }
#else
inline u32 load_word(const u32* p) { return *p; }
#endif

// Number of cumulative bounds <= slot in a pass-1 table: the decoded symbol. The GPU compares 8 bounds per load
// (tables are 32-byte aligned in the pool).
BCMIX_HD inline int count_bounds(const u32* table, int stride, u32 slot) {
    int n = 0;
#if defined(__CUDA_ARCH__)
    const uint4* q = reinterpret_cast<const uint4*>(table);
    for (int i = 0; i < stride / 8; i++) {
        const uint4 v = __ldg(q + i);
        n += ((v.x & 0xffff) <= slot) + ((v.x >> 16) <= slot) + ((v.y & 0xffff) <= slot) + ((v.y >> 16) <= slot) +
             ((v.z & 0xffff) <= slot) + ((v.z >> 16) <= slot) + ((v.w & 0xffff) <= slot) + ((v.w >> 16) <= slot);
    }
#else
    for (int i = 0; i < stride / 2; i++) {
        const u32 w = table[i];
        n += ((w & 0xffff) <= slot) + ((w >> 16) <= slot);
    }
#endif
    return n;
}

BCMIX_HD inline u32 bound(const u32* table, int i) {
    return i < 0 ? 0 : (load_word(table + (i >> 1)) >> (16 * (i & 1))) & 0xffff;
}

struct SymbolDecoder {
    rans::ByteDecoder rd;
    const LookupView* view;

    BCMIX_HD int symbol(int g, int context, int) {
        const u32* table = view->pool + load_word(view->pass1[g] + context);
        const u32 slot = rd.slot(rans::kScale1);
        const int s = count_bounds(table, view->stride[g], slot);
        const u32 start = bound(table, s - 1);
        rd.consume(start, bound(table, s) - start, rans::kScale1);
        return s;
    }
    BCMIX_HD int bit(int p1, int) { return rd.get_bit(p1); }
    BCMIX_HD int raw(int bits, int) { return static_cast<int>(rd.get_raw(bits)); }
};

// Holds copies of the three LookupView fields it needs (pool, pass2, pass2_contexts), so that the per-texel loop
// keeps them in registers.
struct IndexDecoder {
    rans::WordDecoder rd;
    const u32* pool;
    const u32* offsets;   // set h: offsets + h * contexts
    int contexts;

    BCMIX_HD int index(int set, int context, int) {
        const u32* table = pool + load_word(offsets + set * contexts + context);
        const u32 slot = rd.slot();
        const u32 packed = load_word(table + kIndexStride + (slot >> 2));
        const int s = (packed >> (8 * (slot & 3))) & 0xff;
        const u32 freq_start = load_word(table + s);
        rd.consume(freq_start & 0xffff, freq_start >> 16);
        return s;
    }
};

}  // namespace bcmix
