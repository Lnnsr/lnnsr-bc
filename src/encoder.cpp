// SPDX-License-Identifier: MIT
// encode() and the CPU reference decoder.
#include <zstd.h>

#include <future>

#include "container.hpp"
#include "model_data.hpp"
#include "passes.hpp"

namespace bcmix {
namespace {

void check_texture(const Texture& t) {
    require(t.width >= 1 && t.width <= kMaxDimension && t.height >= 1 && t.height <= kMaxDimension,
            "texture width and height must be 1 to 65536");
    require(t.blocks.size() == static_cast<std::size_t>(t.blocks_wide()) * t.blocks_high() * block_bytes(t.format),
            "texture data size does not match its dimensions");
}

std::vector<u8> zstd_compress(const std::vector<u8>& data, int level) {
    std::vector<u8> out(ZSTD_compressBound(data.size()));
    const std::size_t n = ZSTD_compress(out.data(), out.size(), data.data(), data.size(), level);
    if (ZSTD_isError(n)) fail(std::string("zstd: ") + ZSTD_getErrorName(n));
    out.resize(n);
    return out;
}

// Decodes a zstd payload: exactly one frame that declares `expected` bytes (checked before allocating them).
std::vector<u8> zstd_decompress(const u8* data, std::size_t size, std::size_t expected) {
    require(ZSTD_findFrameCompressedSize(data, size) == size && ZSTD_getFrameContentSize(data, size) == expected,
            "corrupt file: bad zstd payload");
    std::vector<u8> out(expected);
    const std::size_t n = ZSTD_decompress(out.data(), out.size(), data, size);
    require(!ZSTD_isError(n) && n == expected, "corrupt file: bad zstd payload");
    return out;
}

struct ModelPayload {
    std::vector<u8> bytes;
    EncodeStats stats;
};

template <class Codec>
ModelPayload encode_with(const Codec& codec, const Model::Data& model, const Texture& t, int threads) {
    using Block = typename Codec::Block;
    const int bw = t.blocks_wide(), bh = t.blocks_high(), height = 4 * bh;
    const std::size_t n = static_cast<std::size_t>(bw) * bh;
    std::vector<Block> originals(n);
    for (std::size_t b = 0; b < n; b++) codec.parse(&t.blocks[b * codec.block_bytes()], originals[b]);

    TableCounts counts1(codec.pass1_specs()), counts2(codec.pass2_specs());
    count_symbols(codec, originals, bw, bh, counts1, counts2);
    BitWriter table_bits;
    const TableFreqs tables1 = choose_tables(counts1, model.pass1_priors, table_bits);
    const TableFreqs tables2 = choose_tables(counts2, model.pass2_priors, table_bits);
    const auto starts1 = tables1.starts(), starts2 = tables2.starts();

    const int segments = segments_per_row(bw), bands1 = (bh + kPass1Band - 1) / kPass1Band;
    const std::size_t pass1_streams = static_cast<std::size_t>(bh) * segments;
    std::vector<std::vector<u8>> streams(pass1_streams + height);

    // Pass 1. Each job is one band segment; its streams are finished as soon as it is done.
    std::vector<Block> blocks = originals;
    std::vector<std::size_t> copied(static_cast<std::size_t>(bands1) * segments, 0);
    std::vector<BandModel<Codec>> band_models(worker_count(copied.size(), threads));
    parallel_for(copied.size(), threads, [&](std::size_t job, int worker) {
        const int r0 = static_cast<int>(job / segments) * kPass1Band, segment = static_cast<int>(job % segments);
        const int rows = std::min(kPass1Band, bh - r0);
        BandModel<Codec>& band = band_models[worker];
        band.reset();
        std::vector<rans::ByteEncoder> encoders(static_cast<std::size_t>(rows));
        std::vector<SymbolEncoder> coders;
        for (auto& e : encoders) coders.push_back({&e, &tables1, &starts1});
        copied[job] = code_pass1_segment(codec, band.state(model.static_table.data(), model.rank.data()),
                                         blocks.data(), originals.data(), bw, bh, r0, segment, coders.data());
        for (int j = 0; j < rows; j++)
            streams[static_cast<std::size_t>(r0 + j) * segments + segment] = encoders[j].finish();
    });

    // Pass 2, band by band.
    std::vector<u32> records(n * Codec::kRecordWords);
    write_all_records(codec, blocks.data(), n, records.data());
    parallel_for(static_cast<std::size_t>((height + kPass2Band - 1) / kPass2Band), threads, [&](std::size_t band, int) {
        const int y0 = static_cast<int>(band) * kPass2Band, rows = std::min(kPass2Band, height - y0);
        std::vector<rans::WordEncoder> encoders(static_cast<std::size_t>(rows));
        std::vector<IndexEncoder> coders;
        for (auto& e : encoders) coders.push_back({&e, &tables2, &starts2});
        code_pass2_band(codec, records.data(), blocks.data(), bw, y0, rows, coders.data());
        for (int j = 0; j < rows; j++) streams[pass1_streams + y0 + j] = encoders[j].finish();
    });

    ModelPayload p;
    std::vector<u8> table_bytes = table_bits.take();
    p.bytes = pack_payload(table_bytes, streams);
    for (std::size_t i = 0; i < streams.size(); i++)
        (i < pass1_streams ? p.stats.pass1_bytes : p.stats.pass2_bytes) += streams[i].size();
    for (std::size_t c : copied) p.stats.copied_blocks += c;
    return p;
}

template <class Codec>
std::vector<u8> decode_with(const Codec& codec, const Model::Data& model, const FileHeader& h, const PayloadView& p,
                            int threads) {
    using Block = typename Codec::Block;
    const int bw = h.blocks_wide(), bh = h.blocks_high(), height = 4 * bh;
    const std::size_t n = static_cast<std::size_t>(bw) * bh;

    BitReader table_bits(p.tables, p.table_bytes);
    const TableFreqs tables1 = read_tables(model.pass1_priors, table_bits);
    const TableFreqs tables2 = read_tables(model.pass2_priors, table_bits);
    LookupBuilder lookup = model.lookup;
    const LookupBuilder::Entry entry = lookup.add(tables1, tables2);
    const LookupView view = lookup.view(entry, lookup.pool().data(), lookup.offsets().data());

    const int segments = segments_per_row(bw), bands1 = (bh + kPass1Band - 1) / kPass1Band;
    const std::size_t pass1_streams = static_cast<std::size_t>(bh) * segments;
    std::vector<Block> blocks(n);
    std::vector<BandModel<Codec>> band_models(worker_count(static_cast<std::size_t>(bands1) * segments, threads));
    parallel_for(static_cast<std::size_t>(bands1) * segments, threads, [&](std::size_t job, int worker) {
        const int r0 = static_cast<int>(job / segments) * kPass1Band, segment = static_cast<int>(job % segments);
        BandModel<Codec>& band = band_models[worker];
        band.reset();
        std::vector<SymbolDecoder> coders(static_cast<std::size_t>(std::min(kPass1Band, bh - r0)));
        for (std::size_t j = 0; j < coders.size(); j++) {
            const std::size_t s = (r0 + j) * segments + segment;
            coders[j].rd.init(p.begin(s), p.end(s));
            coders[j].view = &view;
        }
        code_pass1_segment(codec, band.state(model.static_table.data(), model.rank.data()), blocks.data(),
                           static_cast<const Block*>(nullptr), bw, bh, r0, segment, coders.data());
    });

    std::vector<u32> records(n * Codec::kRecordWords);
    write_all_records(codec, blocks.data(), n, records.data());
    parallel_for(static_cast<std::size_t>((height + kPass2Band - 1) / kPass2Band), threads, [&](std::size_t band, int) {
        const int y0 = static_cast<int>(band) * kPass2Band;
        std::vector<IndexDecoder> coders(static_cast<std::size_t>(std::min(kPass2Band, height - y0)));
        for (std::size_t j = 0; j < coders.size(); j++) {
            const std::size_t s = pass1_streams + y0 + j;
            coders[j].rd.init(p.begin(s), p.end(s));
            coders[j].pool = view.pool;
            coders[j].offsets = view.pass2;
            coders[j].contexts = view.pass2_contexts;
        }
        code_pass2_band(codec, records.data(), blocks.data(), bw, y0, static_cast<int>(coders.size()), coders.data());
    });

    std::vector<u8> out(n * codec.block_bytes());
    for (std::size_t b = 0; b < n; b++) codec.serialize(blocks[b], &out[b * codec.block_bytes()]);
    return out;
}

}  // namespace

std::vector<u8> encode(const Texture& texture, const Model& model, const EncodeOptions& options,
                       EncodeStats* stats) {
    check_texture(texture);
    const Model::Data& m = model_data(model);
    require(texture.format == m.format, "the texture's format does not match the model's");

    std::future<std::vector<u8>> zstd;
    if (options.zstd_fallback)
        zstd = std::async(std::launch::async, [&] { return zstd_compress(texture.blocks, options.zstd_level); });
    ModelPayload p = with_codec(m.format, [&](const auto& codec) { return encode_with(codec, m, texture, options.threads); });

    FileHeader h;
    h.format = texture.format;
    h.srgb = texture.srgb;
    h.width = texture.width;
    h.height = texture.height;
    h.model_id = m.id;
    std::vector<u8> payload = std::move(p.bytes);
    if (zstd.valid()) {
        std::vector<u8> z = zstd.get();
        if (z.size() < payload.size()) {
            payload = std::move(z);
            h.zstd = true;
            h.model_id = 0;
            p.stats = EncodeStats{};
            p.stats.zstd_fallback = true;
        }
    }
    ByteWriter out;
    write_header(out, h);
    out.bytes(payload);
    if (stats) {
        *stats = p.stats;
        stats->total_bytes = out.size();
        stats->header_bytes = out.size() - stats->pass1_bytes - stats->pass2_bytes;
    }
    return out.take();
}

namespace detail {

Texture decode_file(const std::vector<u8>& file, const Model* model, int threads) {
    ByteReader in(file.data(), file.size());
    const FileHeader h = read_header(in);
    Texture t;
    t.format = h.format;
    t.srgb = h.srgb;
    t.width = h.width;
    t.height = h.height;
    const std::size_t size = static_cast<std::size_t>(t.blocks_wide()) * t.blocks_high() * block_bytes(t.format);
    if (h.zstd) {
        t.blocks = zstd_decompress(in.position(), in.remaining(), size);
        return t;
    }
    require(model != nullptr, "this file needs a model to decode");
    const Model::Data& m = model_data(*model);
    require(h.model_id == m.id && h.format == m.format, "the file was coded with a different model");
    const PayloadView p = parse_payload(in, static_cast<std::size_t>(h.pass1_streams()) + h.pass2_streams());
    t.blocks = with_codec(m.format, [&](const auto& codec) { return decode_with(codec, m, h, p, threads); });
    return t;
}

}  // namespace detail

Texture decode(const std::vector<u8>& file, const Model& model, int threads) {
    return detail::decode_file(file, &model, threads);
}

}  // namespace bcmix
