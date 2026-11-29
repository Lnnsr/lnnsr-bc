// SPDX-License-Identifier: MIT
// Model training and the model file.
//
// Training runs the endpoint model over the training textures twice, in raster order with one adaptive state per
// texture: the first pass collects the errors of the candidate predictors (-> their ranking), the second pass the
// bit counts of the static tables. The prior frequency tables come from the symbol counts of the textures as the
// encoder codes them.
//
// Model file (little-endian):
//   "BCMXMODL", u8 version (1), u8 format, u16 0, u64 id, u64 payload size, then the payload as one zstd frame:
//   u8 format, the ranking (bytes), the static tables (i16), the pass-1 and pass-2 prior tables (u16 per symbol).
// The id is the 64-bit FNV-1a hash of the payload; compressed files record it.
#include <zstd.h>

#include <algorithm>
#include <fstream>
#include <iterator>

#include "model_data.hpp"
#include "passes.hpp"

namespace bcmix {
namespace {

constexpr char kMagic[8] = {'B', 'C', 'M', 'X', 'M', 'O', 'D', 'L'};
constexpr u8 kVersion = 1;
constexpr std::size_t kStaticEntries = static_cast<std::size_t>(kStaticContexts) * mixer::kStaticSlots;

u64 fnv1a(const std::vector<u8>& data) {
    u64 h = 0xcbf29ce484222325ull;
    for (u8 b : data) h = (h ^ b) * 0x100000001b3ull;
    return h;
}

template <class Codec>
std::vector<typename Codec::Block> parse_blocks(const Codec& codec, const Texture& t) {
    require(t.format == codec.format(), "training textures must all have the model's format");
    require(t.blocks.size() == static_cast<std::size_t>(t.blocks_wide()) * t.blocks_high() * codec.block_bytes(),
            "texture data size does not match its dimensions");
    std::vector<typename Codec::Block> blocks(t.blocks.size() / codec.block_bytes());
    for (std::size_t b = 0; b < blocks.size(); b++) codec.parse(&t.blocks[b * codec.block_bytes()], blocks[b]);
    return blocks;
}

// One training pass over a texture: every block with endpoints is coded by the endpoint model.
template <class Codec>
void train_texture(const Codec& codec, const Texture& t, const mixer::State& S) {
    using Block = typename Codec::Block;
    const std::vector<Block> originals = parse_blocks(codec, t);
    std::vector<Block> blocks = originals;
    const int bw = t.blocks_wide(), bh = t.blocks_high();
    const mixer::Lut lut{mixer::kStretchTable, mixer::kSquashTable};
    TrainingCoder coder;
    typename Codec::Lane lane{};
    for (int r = 0; r < bh; r++) {
        typename Codec::RowState rs;
        Block* row = &blocks[static_cast<std::size_t>(r) * bw];
        for (int c = 0; c < bw; c++) {
            Block& k = row[c];
            if (!codec.has_endpoints(k)) continue;
            const Block* left = c > 0 ? &row[c - 1] : nullptr;
            const Block* top = r > 0 ? &row[c - bw] : nullptr;
            const Block* top_left = left && top ? &row[c - 1 - bw] : nullptr;
            const Block* match = codec.training_match(rs, k, row, c, left);
            codec.begin(lane, k, left, top, top_left, match, &originals[static_cast<std::size_t>(r) * bw + c]);
            while (lane.more()) {
                lane.read(coder, S, lut);
                lane.update(S);
            }
        }
    }
}

template <class Codec>
std::shared_ptr<Model::Data> train_with(const Codec& codec, const std::vector<Texture>& textures, int threads) {
    constexpr int kSelectors = Codec::kSelectorContexts, kCandidates = Codec::kCandidates;
    const int workers = worker_count(textures.size(), threads);
    std::vector<BandModel<Codec>> bands(workers);

    std::vector<u8> rank(Codec::kRankBytes, 0);
    for (int sc = 0; sc < kSelectors; sc++)
        for (int q = 0; q < kCandidates; q++) rank[sc * kCandidates + q] = static_cast<u8>(q);
    {
        std::vector<std::vector<i64>> stats(workers, std::vector<i64>(2 * kSelectors * kCandidates, 0));
        parallel_for(textures.size(), threads, [&](std::size_t i, int w) {
            bands[w].reset();
            train_texture(codec, textures[i], bands[w].state(nullptr, rank.data(), nullptr, stats[w].data()));
        });
        for (int w = 1; w < workers; w++)
            for (std::size_t i = 0; i < stats[0].size(); i++) stats[0][i] += stats[w][i];
        mixer::rank_candidates(stats[0].data(), kSelectors, kCandidates, rank.data());
    }

    std::vector<i16> static_table(kStaticEntries, 0);
    {
        std::vector<std::vector<u64>> counts(workers, std::vector<u64>(kStaticEntries, 0));
        parallel_for(textures.size(), threads, [&](std::size_t i, int w) {
            bands[w].reset();
            train_texture(codec, textures[i], bands[w].state(nullptr, rank.data(), counts[w].data(), nullptr));
        });
        for (std::size_t i = 0; i < kStaticEntries; i++) {
            u64 n0 = 0, n1 = 0;
            for (int w = 0; w < workers; w++) {
                n0 += counts[w][i] & 0xffffffffu;
                n1 += counts[w][i] >> 32;
            }
            if (n0 + n1 == 0) continue;
            const int p = static_cast<int>((n1 + 0.4) / (n0 + n1 + 0.8) * 4096);
            static_table[i] = mixer::kStretchTable[std::max(1, std::min(4095, p))];
        }
    }

    std::vector<TableCounts> counts1(workers, TableCounts(codec.pass1_specs()));
    std::vector<TableCounts> counts2(workers, TableCounts(codec.pass2_specs()));
    parallel_for(textures.size(), threads, [&](std::size_t i, int w) {
        const Texture& t = textures[i];
        count_symbols(codec, parse_blocks(codec, t), t.blocks_wide(), t.blocks_high(), counts1[w], counts2[w]);
    });
    for (int w = 1; w < workers; w++) {
        counts1[0].merge(counts1[w]);
        counts2[0].merge(counts2[w]);
    }
    return std::make_shared<Model::Data>(codec.format(), std::move(rank), std::move(static_table),
                                         prior_tables(counts1[0], rans::kScale1),
                                         prior_tables(counts2[0], rans::kScale2));
}

std::vector<u8> payload_of(const Model::Data& d) {
    ByteWriter w;
    w.u8_(static_cast<u8>(d.format));
    for (u8 r : d.rank) w.u8_(r);
    for (i16 v : d.static_table) w.u16_(static_cast<u16>(v));
    for (const TableFreqs* t : {&d.pass1_priors, &d.pass2_priors})
        for (const auto& group : t->freqs)
            for (u16 f : group) w.u16_(f);
    return w.take();
}

TableFreqs read_priors(ByteReader& in, std::vector<TableSpec> specs, int scale) {
    TableFreqs t(std::move(specs), scale);
    for (std::size_t g = 0; g < t.specs.size(); g++)
        for (int c = 0; c < t.specs[g].contexts; c++) {
            u32 sum = 0;
            for (int i = 0; i < t.specs[g].alphabet; i++) {
                u16& f = t.freqs[g][static_cast<std::size_t>(c) * t.specs[g].alphabet + i];
                f = in.u16_();
                require(f >= 1, "corrupt model: zero prior frequency");
                sum += f;
            }
            require(sum == (1u << scale), "corrupt model: prior frequencies do not add up");
        }
    return t;
}

template <class Codec>
std::shared_ptr<Model::Data> parse_payload(const Codec& codec, const std::vector<u8>& payload) {
    ByteReader in(payload.data(), payload.size());
    require(in.u8_() == static_cast<u8>(codec.format()), "corrupt model: format mismatch");
    std::vector<u8> rank(Codec::kRankBytes);
    for (std::size_t i = 0; i < rank.size(); i++) {
        rank[i] = in.u8_();
        require(rank[i] < (i < rank.size() / 2 ? Codec::kCandidates : 4), "corrupt model: bad candidate ranking");
    }
    std::vector<i16> static_table(kStaticEntries);
    for (i16& v : static_table) {
        v = static_cast<i16>(in.u16_());
        require(v >= -2047 && v <= 2047, "corrupt model: static table value out of range");
    }
    TableFreqs priors1 = read_priors(in, codec.pass1_specs(), rans::kScale1);
    TableFreqs priors2 = read_priors(in, codec.pass2_specs(), rans::kScale2);
    require(in.remaining() == 0, "corrupt model: trailing data");
    return std::make_shared<Model::Data>(codec.format(), std::move(rank), std::move(static_table), std::move(priors1),
                                         std::move(priors2));
}

}  // namespace

Model::Data::Data(Format f, std::vector<u8> r, std::vector<i16> s, TableFreqs p1, TableFreqs p2)
    : format(f),
      rank(std::move(r)),
      static_table(std::move(s)),
      pass1_priors(std::move(p1)),
      pass2_priors(std::move(p2)),
      lookup(pass1_priors, pass2_priors) {
    id = fnv1a(payload_of(*this));
}

Model Model::train(Format format, const std::vector<Texture>& textures, int threads) {
    require(!textures.empty(), "training needs at least one texture");
    return Model(with_codec(format, [&](const auto& codec) { return train_with(codec, textures, threads); }));
}

Model Model::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open " + path);
    const std::vector<u8> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    ByteReader r(file.data(), file.size());
    require(file.size() >= 32 && std::equal(kMagic, kMagic + 8, r.take(8)), path + ": not a bcmix model");
    require(r.u8_() == kVersion, path + ": unsupported model version");
    const u8 format = r.u8_();
    require((format == 1 || format == 4 || format == 5 || format == 7) && r.u16_() == 0, path + ": corrupt model");
    const u64 id = r.u64_();
    const u64 size = r.u64_();
    require(size <= (u64{1} << 32), path + ": corrupt model");
    std::vector<u8> payload(static_cast<std::size_t>(size));
    const std::size_t n = ZSTD_decompress(payload.data(), payload.size(), r.position(), r.remaining());
    require(!ZSTD_isError(n) && n == payload.size(), path + ": corrupt model");
    std::shared_ptr<Data> d =
        with_codec(static_cast<Format>(format), [&](const auto& codec) { return parse_payload(codec, payload); });
    require(d->id == id, path + ": corrupt model (id mismatch)");
    return Model(std::move(d));
}

void Model::save(const std::string& path) const {
    const std::vector<u8> payload = payload_of(*data_);
    std::vector<u8> packed(ZSTD_compressBound(payload.size()));
    const std::size_t n = ZSTD_compress(packed.data(), packed.size(), payload.data(), payload.size(), 19);
    if (ZSTD_isError(n)) fail(std::string("zstd: ") + ZSTD_getErrorName(n));
    packed.resize(n);
    ByteWriter w;
    for (char c : kMagic) w.u8_(static_cast<u8>(c));
    w.u8_(kVersion);
    w.u8_(static_cast<u8>(data_->format));
    w.u16_(0);
    w.u64_(data_->id);
    w.u64_(payload.size());
    w.bytes(packed);
    const std::vector<u8> file = w.take();
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    if (!out) fail("cannot write " + path);
}

Format Model::format() const { return data_->format; }
std::uint64_t Model::id() const { return data_->id; }

}  // namespace bcmix
