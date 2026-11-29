// SPDX-License-Identifier: MIT
#include "tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace bcmix {
namespace {

// Frequencies for observed symbols only (others 0), summing to `total`; the most frequent symbol absorbs the
// rounding error.
void quantize(const u64* count, int n, u32 total, u16* f) {
    u64 sum_count = 0;
    for (int i = 0; i < n; i++) sum_count += count[i];
    i64 sum = 0;
    int big = 0;
    for (int i = 0; i < n; i++) {
        f[i] = count[i] ? static_cast<u16>(std::max<u64>(1, count[i] * total / sum_count)) : 0;
        sum += f[i];
        if (f[i] > f[big]) big = i;
    }
    const i64 fix = static_cast<i64>(total) - sum;
    if (f[big] + fix >= 1) {
        f[big] = static_cast<u16>(f[big] + fix);
        return;
    }
    // Rounding up the many rare symbols overshot the total: take the excess from the largest frequencies.
    for (i64 need = -fix; need > 0; need--) {
        u16* top = std::max_element(f, f + n);
        (*top)--;
    }
}

// Prior frequencies: smoothed so that every symbol is codable.
void quantize_prior(const u64* count, int n, u32 total, u16* f) {
    double t = 0, smoothed[kMaxAlphabet];
    for (int i = 0; i < n; i++) {
        smoothed[i] = static_cast<double>(count[i]) + 0.02;
        t += smoothed[i];
    }
    i64 sum = 0;
    int big = 0;
    for (int i = 0; i < n; i++) {
        f[i] = static_cast<u16>(std::max(1.0, std::floor(smoothed[i] * total / t)));
        sum += f[i];
        if (f[i] > f[big]) big = i;
    }
    f[big] = static_cast<u16>(f[big] + (static_cast<i64>(total) - sum));
}

double coded_bits(const u64* count, const u16* f, int n, u32 total) {
    double bits = 0;
    for (int i = 0; i < n; i++)
        if (count[i]) bits += static_cast<double>(count[i]) * std::log2(static_cast<double>(total) / f[i]);
    return bits;
}

int gamma_bits(u32 v) {
    int n = 0;
    while ((v >> n) > 1) n++;
    return 2 * n + 1;
}

// Own table: gamma(k + 1) for k used symbols, then for each its index delta (gamma) and, except for the last,
// its frequency (gamma); the last frequency is the remainder.
int description_bits(const u16* f, int n) {
    int bits = 0, k = 0, prev = -1;
    for (int i = 0; i < n; i++) {
        if (!f[i]) continue;
        bits += gamma_bits(static_cast<u32>(i - prev)) + gamma_bits(f[i]);
        prev = i;
        k++;
    }
    if (k > 0) bits -= gamma_bits(f[prev]);
    return bits + gamma_bits(static_cast<u32>(k + 1));
}

void write_description(BitWriter& out, const u16* f, int n) {
    int k = 0, last = -1;
    for (int i = 0; i < n; i++)
        if (f[i]) k++, last = i;
    out.gamma(static_cast<u32>(k + 1));
    int prev = -1;
    for (int i = 0; i < n; i++) {
        if (!f[i]) continue;
        out.gamma(static_cast<u32>(i - prev));
        if (i != last) out.gamma(f[i]);
        prev = i;
    }
}

void read_description(BitReader& in, u16* f, int n, u32 total) {
    std::fill(f, f + n, 0);
    const u32 k = in.gamma() - 1;
    require(k >= 1, "corrupt file: empty frequency table");
    int symbol = -1;
    u32 sum = 0;
    for (u32 j = 0; j < k; j++) {
        const u32 step = in.gamma();
        require(step <= static_cast<u32>(n - 1 - symbol), "corrupt file: frequency table symbol out of range");
        symbol += static_cast<int>(step);
        if (j + 1 < k) {
            const u32 v = in.gamma();
            require(v < total && sum + v < total, "corrupt file: frequency table overflows");
            f[symbol] = static_cast<u16>(v);
            sum += v;
        } else {
            f[symbol] = static_cast<u16>(total - sum);
        }
    }
}

}  // namespace

TableFreqs::TableFreqs(std::vector<TableSpec> s, int scale_bits) : specs(std::move(s)), scale(scale_bits) {
    for (const TableSpec& t : specs) {
        freqs.emplace_back(static_cast<std::size_t>(t.contexts) * t.alphabet, 0);
        own.emplace_back(static_cast<std::size_t>(t.contexts), 0);
    }
}

TableCounts::TableCounts(std::vector<TableSpec> s) : specs(std::move(s)) {
    for (const TableSpec& t : specs) counts.emplace_back(static_cast<std::size_t>(t.contexts) * t.alphabet, 0);
}

void TableCounts::merge(const TableCounts& other) {
    for (std::size_t g = 0; g < counts.size(); g++)
        for (std::size_t i = 0; i < counts[g].size(); i++) counts[g][i] += other.counts[g][i];
}

std::vector<std::vector<u16>> TableFreqs::starts() const {
    std::vector<std::vector<u16>> out;
    for (std::size_t g = 0; g < specs.size(); g++) {
        const int a = specs[g].alphabet;
        out.emplace_back(freqs[g].size());
        for (std::size_t c = 0; c < static_cast<std::size_t>(specs[g].contexts); c++) {
            u32 start = 0;
            for (int i = 0; i < a; i++) {
                out[g][c * a + i] = static_cast<u16>(start);
                start += freqs[g][c * a + i];
            }
        }
    }
    return out;
}

TableFreqs prior_tables(const TableCounts& counts, int scale) {
    TableFreqs out(counts.specs, scale);
    for (std::size_t g = 0; g < counts.specs.size(); g++) {
        const TableSpec& s = counts.specs[g];
        for (std::size_t c = 0; c < static_cast<std::size_t>(s.contexts); c++)
            quantize_prior(&counts.counts[g][c * s.alphabet], s.alphabet, 1u << scale, &out.freqs[g][c * s.alphabet]);
    }
    return out;
}

TableFreqs choose_tables(const TableCounts& counts, const TableFreqs& priors, BitWriter& out) {
    TableFreqs result(counts.specs, priors.scale);
    const u32 total = 1u << priors.scale;
    for (std::size_t g = 0; g < counts.specs.size(); g++) {
        const TableSpec& s = counts.specs[g];
        for (int c = 0; c < s.contexts; c++) {
            const u64* count = &counts.counts[g][static_cast<std::size_t>(c) * s.alphabet];
            const u16* prior = priors.table(static_cast<int>(g), c);
            u16* f = &result.freqs[g][static_cast<std::size_t>(c) * s.alphabet];
            u64 n = 0;
            for (int i = 0; i < s.alphabet; i++) n += count[i];
            u16 own[kMaxAlphabet];
            bool use_own = false;
            if (n > 0) {
                quantize(count, s.alphabet, total, own);
                use_own = description_bits(own, s.alphabet) + coded_bits(count, own, s.alphabet, total) <
                          coded_bits(count, prior, s.alphabet, total);
            }
            out.bit(use_own);
            result.own[g][c] = use_own;
            if (use_own) {
                write_description(out, own, s.alphabet);
                std::copy(own, own + s.alphabet, f);
            } else {
                std::copy(prior, prior + s.alphabet, f);
            }
        }
    }
    return result;
}

TableFreqs read_tables(const TableFreqs& priors, BitReader& in) {
    TableFreqs result(priors.specs, priors.scale);
    for (std::size_t g = 0; g < priors.specs.size(); g++) {
        const TableSpec& s = priors.specs[g];
        for (int c = 0; c < s.contexts; c++) {
            u16* f = &result.freqs[g][static_cast<std::size_t>(c) * s.alphabet];
            result.own[g][c] = static_cast<u8>(in.bit());
            if (result.own[g][c]) read_description(in, f, s.alphabet, 1u << priors.scale);
            else std::copy_n(priors.table(static_cast<int>(g), c), s.alphabet, f);
        }
    }
    return result;
}

LookupBuilder::LookupBuilder(const TableFreqs& pass1_priors, const TableFreqs& pass2_priors)
    : pass1_specs_(pass1_priors.specs), pass2_specs_(pass2_priors.specs) {
    require(pass1_specs_.size() <= kMaxPass1Groups, "too many pass-1 table groups");
    require(pass2_specs_.size() <= 2 && pass1_priors.scale == rans::kScale1 && pass2_priors.scale == rans::kScale2,
            "unexpected table layout");
    for (std::size_t g = 0; g < pass1_specs_.size(); g++) {
        const TableSpec& s = pass1_specs_[g];
        stride_.push_back((s.alphabet + 15) / 16 * 16);
        prior1_.emplace_back();
        for (int c = 0; c < s.contexts; c++)
            prior1_[g].push_back(append_pass1(pass1_priors.table(static_cast<int>(g), c), s.alphabet, stride_[g]));
    }
    for (std::size_t g = 0; g < pass2_specs_.size(); g++) {
        const TableSpec& s = pass2_specs_[g];
        require(s.alphabet <= kIndexStride && s.contexts == pass2_specs_[0].contexts, "unexpected index tables");
        prior2_.emplace_back();
        for (int c = 0; c < s.contexts; c++)
            prior2_[g].push_back(append_pass2(pass2_priors.table(static_cast<int>(g), c), s.alphabet));
    }
    prior_words_ = pool_.size();
}

u32 LookupBuilder::append_pass1(const u16* freqs, int alphabet, int stride) {
    const std::size_t at = pool_.size();
    std::vector<u16> upper(static_cast<std::size_t>(stride), static_cast<u16>(rans::kTotal1));
    u32 acc = 0;
    for (int i = 0; i < alphabet; i++) upper[i] = static_cast<u16>(acc += freqs[i]);
    require(acc == rans::kTotal1, "frequency table does not add up");
    pool_.resize(at + static_cast<std::size_t>(stride) / 2);
    std::memcpy(&pool_[at], upper.data(), upper.size() * sizeof(u16));
    require(at <= 0xffffffffu, "lookup tables too large");
    return static_cast<u32>(at);
}

u32 LookupBuilder::append_pass2(const u16* freqs, int alphabet) {
    u32 sum = 0;
    for (int i = 0; i < alphabet; i++) sum += freqs[i];
    require(sum == rans::kTotal2, "frequency table does not add up");
    const std::size_t at = pool_.size();
    pool_.resize(at + kIndexTableWords, 0);
    u8* symbol_of_slot = reinterpret_cast<u8*>(&pool_[at + kIndexStride]);
    u32 start = 0;
    for (int i = 0; i < alphabet; i++) {
        pool_[at + i] = (static_cast<u32>(freqs[i]) << 16) | start;
        std::memset(symbol_of_slot + start, i, freqs[i]);
        start += freqs[i];
    }
    require(at <= 0xffffffffu, "lookup tables too large");
    return static_cast<u32>(at);
}

LookupBuilder::Entry LookupBuilder::add(const TableFreqs& pass1, const TableFreqs& pass2) {
    Entry e{};
    for (std::size_t g = 0; g < pass1_specs_.size(); g++) {
        e.pass1[g] = offsets_.size();
        for (int c = 0; c < pass1_specs_[g].contexts; c++)
            offsets_.push_back(pass1.own[g][c]
                                   ? append_pass1(pass1.table(static_cast<int>(g), c), pass1_specs_[g].alphabet, stride_[g])
                                   : prior1_[g][c]);
    }
    e.pass2 = offsets_.size();
    for (std::size_t g = 0; g < pass2_specs_.size(); g++)
        for (int c = 0; c < pass2_specs_[g].contexts; c++)
            offsets_.push_back(pass2.own[g][c] ? append_pass2(pass2.table(static_cast<int>(g), c), pass2_specs_[g].alphabet)
                                               : prior2_[g][c]);
    return e;
}

void LookupBuilder::clear() {
    pool_.resize(prior_words_);
    offsets_.clear();
}

LookupView LookupBuilder::view(const Entry& entry, const u32* pool, const u32* offsets) const {
    LookupView v{};
    v.pool = pool;
    for (std::size_t g = 0; g < pass1_specs_.size(); g++) {
        v.pass1[g] = offsets + entry.pass1[g];
        v.stride[g] = stride_[g];
    }
    v.pass2 = offsets + entry.pass2;
    v.pass2_contexts = pass2_specs_.empty() ? 0 : pass2_specs_[0].contexts;
    return v;
}

}  // namespace bcmix
