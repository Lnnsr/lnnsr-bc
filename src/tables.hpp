// SPDX-License-Identifier: MIT
// Static frequency tables for the table-coded symbols of a texture, and the lookups that decode them.
//
// Each codec declares groups of tables ("specs"): pass-1 groups (block header symbols, 12-bit frequencies) and
// pass-2 groups, one per index set (texel indices, 10-bit frequencies). A group has `contexts` tables over
// `alphabet` symbols. For every context the encoder either uses the model's prior table (1 flag bit) or stores its
// own table (flag bit + description), whichever is smaller for the counted symbols.
#pragma once

#include <vector>

#include "bitstream.hpp"
#include "common.hpp"
#include "rans.hpp"

namespace bcmix {

struct TableSpec {
    int contexts;
    int alphabet;   // at most kMaxAlphabet
};

constexpr int kMaxAlphabet = 64;

// Symbol counts of one texture (or a training set), one vector per group: contexts * alphabet.
struct TableCounts {
    std::vector<TableSpec> specs;
    std::vector<std::vector<u64>> counts;

    explicit TableCounts(std::vector<TableSpec> s);
    void add(int g, int context, int symbol) {
        counts[g][static_cast<std::size_t>(context) * specs[g].alphabet + symbol]++;
    }
    void merge(const TableCounts& other);
};

// Frequencies summing to 2^scale for every context of every group.
struct TableFreqs {
    TableFreqs() = default;
    TableFreqs(std::vector<TableSpec> s, int scale_bits);   // all zero

    std::vector<TableSpec> specs;
    int scale = 0;
    std::vector<std::vector<u16>> freqs;   // per group: contexts * alphabet
    std::vector<std::vector<u8>> own;      // per group and context: 1 if the file stores this table

    const u16* table(int g, int context) const {
        return &freqs[g][static_cast<std::size_t>(context) * specs[g].alphabet];
    }
    // Exclusive prefix sums of table(g, context), for the encoder.
    std::vector<std::vector<u16>> starts() const;
};

// Prior tables from training counts: every symbol gets a non-zero frequency.
TableFreqs prior_tables(const TableCounts& counts, int scale);

// The tables of one texture: chooses prior or own table per context and serializes the choice.
TableFreqs choose_tables(const TableCounts& counts, const TableFreqs& priors, BitWriter& out);
TableFreqs read_tables(const TableFreqs& priors, BitReader& in);

// Decoding lookups. All tables live in a pool of 32-bit words: the model's prior tables, then the own tables of
// the textures being decoded. Per texture and group, an array of offsets gives each context's table in the pool:
//   pass-1 group: the cumulative upper bound of every symbol (u16), `stride` entries: the alphabet rounded up to
//                 a multiple of 16 (the GPU compares 8 bounds per 128-bit load), padded with 2^12;
//   pass-2 set:   kIndexStride words (freq << 16 | start per symbol), then 2^10 bytes: the symbol of each slot.
constexpr int kMaxPass1Groups = 8;
constexpr int kIndexStride = 16;
constexpr int kIndexTableWords = kIndexStride + (1 << rans::kScale2) / 4;
// Every table occupies a multiple of 8 words (pass-1 strides are multiples of 16 entries of 16 bits), so on a
// 32-byte aligned pool every table is 32-byte aligned, as the GPU's 128-bit loads require.
static_assert(kIndexTableWords % 8 == 0, "pass-2 tables must keep the pool 32-byte aligned");

struct LookupView {
    const u32* pool;
    const u32* pass1[kMaxPass1Groups];   // per group: offsets of the contexts' tables
    int stride[kMaxPass1Groups];
    const u32* pass2;                    // index set h: offsets at pass2 + h * pass2_contexts
    int pass2_contexts;
};

class LookupBuilder {
public:
    // Where a texture's offset arrays start in offsets().
    struct Entry {
        std::size_t pass1[kMaxPass1Groups];
        std::size_t pass2;
    };

    LookupBuilder(const TableFreqs& pass1_priors, const TableFreqs& pass2_priors);

    Entry add(const TableFreqs& pass1, const TableFreqs& pass2);
    void clear();   // drops the textures added so far; the priors stay at the start of the pool

    const std::vector<u32>& pool() const { return pool_; }
    std::size_t prior_words() const { return prior_words_; }
    const std::vector<u32>& offsets() const { return offsets_; }

    // The view of one texture, given where pool() and offsets() are in memory (host or device).
    LookupView view(const Entry& entry, const u32* pool, const u32* offsets) const;

private:
    u32 append_pass1(const u16* freqs, int alphabet, int stride);
    u32 append_pass2(const u16* freqs, int alphabet);

    std::vector<TableSpec> pass1_specs_, pass2_specs_;
    std::vector<int> stride_;
    std::vector<std::vector<u32>> prior1_, prior2_;   // pool offsets of the prior tables
    std::vector<u32> pool_, offsets_;
    std::size_t prior_words_ = 0;
};

}  // namespace bcmix
