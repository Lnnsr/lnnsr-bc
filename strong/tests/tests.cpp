// SPDX-License-Identifier: MIT
// Unit and round-trip tests. Synthetic textures stand in for real ones: smooth endpoint fields with noise,
// repeated blocks and runs, so that every model path (copies, index copies, all BC7 modes) is exercised.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "bc7/format.hpp"
#include "bcmix/bcmix.hpp"
#include "bcn/format.hpp"
#include "bitstream.hpp"
#include "container.hpp"
#include "mixer.hpp"
#include "rans.hpp"
#include "tables.hpp"

using namespace bcmix;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            g_failures++;                                                        \
        }                                                                        \
    } while (0)

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const Error&) {
        return true;
    }
    return false;
}

// ------------------------------------------------------------------------------------------ building blocks

void test_bitstream() {
    std::mt19937 rng(1);
    BitWriter w;
    ByteWriter bw;
    std::vector<u32> values;
    for (int i = 0; i < 1000; i++) {
        const u32 v = 1 + (rng() >> (rng() % 32));
        values.push_back(v);
        w.gamma(v);
        bw.varint(v * 977ull);
    }
    const std::vector<u8> bits = w.take(), bytes = bw.take();
    BitReader r(bits.data(), bits.size());
    ByteReader br(bytes.data(), bytes.size());
    for (u32 v : values) {
        CHECK(r.gamma() == v);
        CHECK(br.varint() == v * 977ull);
    }
    CHECK(throws([&] {
        for (int i = 0; i < 64; i++) r.bit();
    }));
}

void test_rans() {
    std::mt19937 rng(2);
    struct Op {
        int kind, p1, start, freq, bits, value;
    };
    std::vector<Op> ops;
    rans::ByteEncoder e1;
    for (int i = 0; i < 20000; i++) {
        Op op{static_cast<int>(rng() % 3), 0, 0, 0, 0, 0};
        if (op.kind == 0) {
            op.p1 = 1 + static_cast<int>(rng() % 4095);
            op.value = static_cast<int>(rng() % 4096) < op.p1;
            e1.put_bit(op.p1, op.value);
        } else if (op.kind == 1) {
            op.freq = 1 + static_cast<int>(rng() % 4000);
            op.start = static_cast<int>(rng() % (4096 - op.freq + 1));
            e1.put(op.start, op.freq, rans::kScale1);
        } else {
            op.bits = 1 + static_cast<int>(rng() % 8);
            op.value = static_cast<int>(rng() % (1u << op.bits));
            e1.put(op.value, 1, op.bits);
        }
        ops.push_back(op);
    }
    const std::vector<u8> s1 = e1.finish();
    rans::ByteDecoder d1;
    d1.init(s1.data(), s1.data() + s1.size());
    bool ok = true;
    for (const Op& op : ops) {
        if (op.kind == 0) {
            ok &= d1.get_bit(op.p1) == op.value;
        } else if (op.kind == 1) {
            const u32 slot = d1.slot(rans::kScale1);
            ok &= slot >= static_cast<u32>(op.start) && slot < static_cast<u32>(op.start + op.freq);
            d1.consume(op.start, op.freq, rans::kScale1);
        } else {
            ok &= static_cast<int>(d1.get_raw(op.bits)) == op.value;
        }
    }
    CHECK(ok);
    CHECK(d1.p == d1.end);

    rans::WordEncoder e2;
    std::vector<std::pair<u32, u32>> symbols;
    for (int i = 0; i < 20000; i++) {
        const u32 freq = 1 + rng() % 1000, start = rng() % (1024 - freq + 1);
        symbols.push_back({start, freq});
        e2.put((freq << 16) | start);
    }
    const std::vector<u8> s2 = e2.finish();
    rans::WordDecoder d2;
    d2.init(s2.data(), s2.data() + s2.size());
    ok = true;
    for (auto [start, freq] : symbols) {
        ok &= d2.slot() >= start && d2.slot() < start + freq;
        d2.consume(start, freq);
    }
    CHECK(ok);
    CHECK(d2.p == d2.end);
}

// The integer-only slot probability equals the float formula of the format. A quick sample here (small counts, the
// edges and random counts); tools/probability_check.cpp checks all 2^32 counts.
void test_count_probability() {
    using mixer::Count;
    auto same = [](u32 n0, u32 n1) {
        const Count c = n0 | (n1 << 16);
        return mixer::count_probability(c) == mixer::count_probability_integer(c);
    };
    int bad = 0;
    for (u32 n1 = 0; n1 < 512; n1++)
        for (u32 n0 = 0; n0 < 512; n0++) bad += !same(n0, n1);
    for (u32 v = 0; v <= 0xffff; v++) bad += !same(v, 0) + !same(0, v) + !same(v, v) + !same(0xffff, v) + !same(v, 0xffff);
    std::mt19937 rng(11);
    for (int i = 0; i < 1000000; i++) bad += !same(rng() & 0xffff, rng() & 0xffff);
    CHECK(bad == 0);
    CHECK(mixer::count_probability_integer(0) == 2048);
    CHECK(mixer::count_probability_integer(0xffffu) == 1);
    CHECK(mixer::count_probability_integer(0xffff0000u) == 4095);
}

void test_tables() {
    std::mt19937 rng(3);
    const std::vector<TableSpec> specs = {{5, 9}, {3, 64}, {7, 2}};
    TableCounts training(specs), counts(specs);
    for (int i = 0; i < 5000; i++) {
        const int g = static_cast<int>(rng() % 3), c = static_cast<int>(rng() % specs[g].contexts);
        training.add(g, c, static_cast<int>(rng() % specs[g].alphabet));
        if (rng() % 2) counts.add(g, c, static_cast<int>((rng() % 3) * (rng() % 3)) % specs[g].alphabet);
    }
    const TableFreqs priors = prior_tables(training, rans::kScale1);
    BitWriter w;
    const TableFreqs chosen = choose_tables(counts, priors, w);
    const std::vector<u8> bits = w.take();
    BitReader r(bits.data(), bits.size());
    const TableFreqs read = read_tables(priors, r);
    CHECK(read.freqs == chosen.freqs);
    CHECK(read.own == chosen.own);
    for (std::size_t g = 0; g < specs.size(); g++)
        for (int c = 0; c < specs[g].contexts; c++) {
            u32 sum = 0;
            for (int i = 0; i < specs[g].alphabet; i++) sum += chosen.table(static_cast<int>(g), c)[i];
            CHECK(sum == rans::kTotal1);
        }
}

// ------------------------------------------------------------------------------------------ synthetic textures

// A smooth value field with noise, 0-255.
struct Field {
    double fx, fy, phase;
    int noise;
    int at(int x, int y, std::mt19937& rng) const {
        const double v = 127.5 + 100 * std::sin(fx * x + phase) * std::cos(fy * y + phase * 0.5);
        return std::clamp(static_cast<int>(v) + static_cast<int>(rng() % (2 * noise + 1)) - noise, 0, 255);
    }
};

std::vector<u8> bc7_blocks(int bw, int bh, u32 seed) {
    std::mt19937 rng(seed);
    const Field fields[4] = {{0.11, 0.07, 0.3, 6}, {0.05, 0.13, 1.1, 6}, {0.09, 0.04, 2.0, 6}, {0.02, 0.03, 0.0, 3}};
    const bc7::Tables& T = bc7::host_tables();
    std::vector<u8> out(static_cast<std::size_t>(bw) * bh * 16);
    for (int y = 0; y < bh; y++)
        for (int x = 0; x < bw; x++) {
            u8* dst = &out[(static_cast<std::size_t>(y) * bw + x) * 16];
            const u32 r = rng() % 100;
            if (x > 0 && r < 15) {   // repeat a block from up to 16 columns to the left
                const int d = 1 + static_cast<int>(rng() % std::min(x, 16));
                std::copy_n(dst - 16 * d, 16, dst);
                continue;
            }
            if (r == 15) {   // reserved mode
                for (int i = 0; i < 16; i++) dst[i] = static_cast<u8>(rng());
                dst[0] = 0;
                continue;
            }
            bc7::Block b{};
            b.mode = static_cast<u8>(((x / 8 + y / 8) * 3 + rng() % 2) % bc7::kModes);
            const bc7::ModeInfo& M = T.mode[b.mode];
            b.part = static_cast<u8>(M.partition_bits ? (x / 4 + rng() % 2) % (1 << M.partition_bits) : 0);
            b.rot = static_cast<u8>(rng() % (1u << (M.rotation_bits + M.selector_bits)));
            for (int c = 0; c < 4; c++) {
                const int bits = c < 3 ? M.color_bits : M.alpha_bits;
                for (int e = 0; e < 2 * M.subsets && bits; e++) {
                    const int v = fields[c].at(4 * x + e, 4 * y + e, rng);
                    b.E[c][e] = static_cast<u8>(v >> (8 - bits));
                }
            }
            for (int q = 0; q < bc7::pbit_count(M); q++) b.P[q] = static_cast<u8>(rng() % 2);
            const u16 anchors = T.anchor_mask[b.mode][b.part];
            const int pattern = static_cast<int>(rng() % 3);
            for (int t = 0; t < 16; t++) {
                const int bits1 = M.index_bits - ((anchors >> t) & 1);
                const int v1 = pattern == 0 ? t : (pattern == 1 ? (t & 3) * 5 : static_cast<int>(rng()));
                b.I1[t] = static_cast<u8>(v1 & ((1 << bits1) - 1));
                if (M.index2_bits) b.I2[t] = static_cast<u8>((t / 3) & ((1 << (M.index2_bits - (t == 0))) - 1));
            }
            if (rng() % 10 == 0 && x > 0) {   // indices of the left block
                bc7::Block left;
                bc7::parse(dst - 16, left);
                if (left.mode == b.mode && left.part == b.part) std::copy_n(left.I1, 16, b.I1), std::copy_n(left.I2, 16, b.I2);
            }
            bc7::serialize(b, dst);
        }
    return out;
}

std::vector<u8> bcn_blocks(int f, int bw, int bh, u32 seed) {
    std::mt19937 rng(seed);
    const Field fields[3] = {{0.08, 0.05, 0.7, 5}, {0.04, 0.09, 1.9, 5}, {0.06, 0.06, 2.6, 5}};
    const std::size_t bb = f == 5 ? 16 : 8;
    std::vector<u8> out(static_cast<std::size_t>(bw) * bh * bb);
    for (int y = 0; y < bh; y++)
        for (int x = 0; x < bw; x++) {
            u8* dst = &out[(static_cast<std::size_t>(y) * bw + x) * bb];
            if (x > 0 && rng() % 100 < 15) {
                const int d = 1 + static_cast<int>(rng() % std::min(x, 16));
                std::copy_n(dst - bb * d, bb, dst);
                continue;
            }
            bcn::Block b{};
            for (int c = 0; c < bcn::channels(f); c++) {
                const int bits = bcn::channel_bits(f, c);
                for (int e = 0; e < 2; e++) b.E[c][e] = static_cast<u8>(fields[c].at(4 * x + 3 * e, 4 * y, rng) >> (8 - bits));
                if (rng() % 4 == 0) std::swap(b.E[c][0], b.E[c][1]);   // the other palette type
            }
            const int levels = f == 1 ? 4 : 8, pattern = static_cast<int>(rng() % 3);
            for (int t = 0; t < 16; t++) {
                b.I1[t] = static_cast<u8>((pattern == 0 ? t / 2 : (pattern == 1 ? (t & 3) : rng())) % levels);
                b.I2[t] = static_cast<u8>((t + pattern) % levels);
            }
            bcn::serialize(f, b, dst);
        }
    return out;
}

Texture make_texture(Format format, u32 width, u32 height, u32 seed) {
    Texture t;
    t.format = format;
    t.width = width;
    t.height = height;
    t.srgb = format == Format::BC7 && seed % 2;
    const int bw = t.blocks_wide(), bh = t.blocks_high();
    t.blocks = format == Format::BC7 ? bc7_blocks(bw, bh, seed) : bcn_blocks(static_cast<int>(format), bw, bh, seed);
    return t;
}

void test_block_formats() {
    std::mt19937 rng(4);
    bool ok = true;
    for (int i = 0; i < 20000; i++) {   // any 128 bits are a valid BC7 block
        u8 src[16], dst[16];
        for (u8& b : src) b = static_cast<u8>(rng());
        if (i % 4) src[0] = static_cast<u8>(1 << (i % 8));
        bc7::Block b;
        bc7::parse(src, b);
        bc7::serialize(b, dst);
        ok &= std::equal(src, src + 16, dst);
    }
    for (int f : {1, 4, 5})
        for (int i = 0; i < 5000; i++) {
            u8 src[16], dst[16];
            for (u8& b : src) b = static_cast<u8>(rng());
            bcn::Block b;
            bcn::parse(f, src, b);
            bcn::serialize(f, b, dst);
            ok &= std::equal(src, src + (f == 5 ? 16 : 8), dst);
        }
    CHECK(ok);
}

// ------------------------------------------------------------------------------------------ codec

// A model-coded file taken apart, to build corrupt variants of it.
struct ParsedFile {
    std::vector<u8> header, tables;
    std::vector<std::vector<u8>> streams;
    std::size_t pass1_streams = 0;
};

ParsedFile take_apart(const std::vector<u8>& file) {
    ByteReader in(file.data(), file.size());
    const FileHeader h = read_header(in);
    const PayloadView v = parse_payload(in, static_cast<std::size_t>(h.pass1_streams()) + h.pass2_streams());
    ParsedFile p;
    p.header.assign(file.begin(), file.begin() + kFileHeaderBytes);
    p.tables.assign(v.tables, v.tables + v.table_bytes);
    for (std::size_t i = 0; i < v.ends.size(); i++) p.streams.emplace_back(v.begin(i), v.end(i));
    p.pass1_streams = static_cast<std::size_t>(h.pass1_streams());
    return p;
}

std::vector<u8> put_together(const ParsedFile& p) {
    std::vector<u8> file = p.header;
    const std::vector<u8> payload = pack_payload(p.tables, p.streams);
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

// Corrupt files that once broke the decoder: an empty stream (the rANS state must not stall) and a frequency
// table whose symbol step is 2^32 - 1 (it must not write outside the table). The last one must be rejected.
std::vector<std::vector<u8>> crafted_files(const std::vector<u8>& file) {
    const ParsedFile original = take_apart(file);
    std::vector<std::vector<u8>> out;
    for (std::size_t s : {std::size_t{0}, original.pass1_streams}) {   // the first pass-1 and pass-2 streams
        ParsedFile p = original;
        p.streams[s + 1].insert(p.streams[s + 1].begin(), p.streams[s].begin(), p.streams[s].end());
        p.streams[s].clear();
        out.push_back(put_together(p));
    }
    ParsedFile p = original;
    BitWriter tables;
    tables.bit(1);               // context 0 of group 0 has its own table:
    tables.gamma(3);             //   two symbols,
    tables.gamma(0xffffffffu);   //   the first 2^32 - 1 symbols after symbol -1
    p.tables = tables.take();
    out.push_back(put_together(p));
    return out;
}

void test_codec(Format format) {
    std::vector<Texture> training;
    for (u32 s = 0; s < 3; s++) training.push_back(make_texture(format, 256, 128, 100 + s));
    const Model model = Model::train(format, training, 4);

    const std::string path = std::string("test_model_") + format_name(format) + ".bcmm";
    model.save(path);
    const Model loaded = Model::load(path);
    std::remove(path.c_str());
    CHECK(loaded.id() == model.id() && loaded.format() == format);

    // Sizes cover partial blocks, several pass-1 bands and segments, and tiny textures.
    const std::vector<std::pair<u32, u32>> sizes = {{1, 1}, {5, 9}, {64, 64}, {2052, 132}, {300, 520}};
    std::vector<std::vector<u8>> files;
    std::vector<Texture> textures;
    u32 seed = 7;
    for (auto [w, h] : sizes) {
        const Texture t = make_texture(format, w, h, seed++);
        EncodeOptions options;
        options.zstd_fallback = false;
        EncodeStats stats;
        const std::vector<u8> file = encode(t, loaded, options, &stats);
        CHECK(stats.total_bytes == file.size() && !stats.zstd_fallback);
        const Texture back = decode(file, model, 3);
        CHECK(back.blocks == t.blocks && back.width == w && back.height == h && back.srgb == t.srgb);
        EncodeOptions one_thread = options;
        one_thread.threads = 1;
        CHECK(encode(t, model, one_thread) == file);   // deterministic, whatever the thread count
        files.push_back(file);
        textures.push_back(t);
    }
    std::printf("  %s: %zu-byte texture -> %zu bytes\n", format_name(format), textures[3].blocks.size(), files[3].size());

    // A flat texture costs the model its fixed per-stream overhead; zstd stores it in a few bytes.
    Texture flat = make_texture(format, 256, 256, 1);
    const std::size_t bb = block_bytes(format);
    for (std::size_t i = bb; i < flat.blocks.size(); i++) flat.blocks[i] = flat.blocks[i % bb];
    EncodeStats stats;
    const std::vector<u8> fallback = encode(flat, model, EncodeOptions{}, &stats);
    CHECK(stats.zstd_fallback && fallback.size() < 100);
    CHECK(decode(fallback, model).blocks == flat.blocks);
    files.push_back(fallback);
    textures.push_back(flat);
    std::mt19937 rng(5);

    // Corrupt files: decoding throws or produces some texture, but never reads outside the file.
    const std::vector<u8>& file = files[2];
    for (std::size_t cut = 0; cut < file.size(); cut += 1 + cut / 4) {
        const std::vector<u8> truncated(file.begin(), file.begin() + static_cast<std::ptrdiff_t>(cut));
        CHECK(throws([&] { decode(truncated, model); }));
    }
    for (int i = 0; i < 200; i++) {
        std::vector<u8> damaged = file;
        damaged[kFileHeaderBytes + rng() % (damaged.size() - kFileHeaderBytes)] ^= static_cast<u8>(1 + rng() % 255);
        try {
            decode(damaged, model);
        } catch (const Error&) {
        }
    }
    std::vector<u8> other_model = file;
    other_model[16] ^= 1;
    CHECK(throws([&] { decode(other_model, model); }));
    const std::vector<std::vector<u8>> crafted = crafted_files(file);
    for (std::size_t i = 0; i + 1 < crafted.size(); i++) {
        try {
            decode(crafted[i], model);
        } catch (const Error&) {
        }
    }
    CHECK(throws([&] { decode(crafted.back(), model); }));

    if (GpuDecoder::available()) {
        GpuDecoder gpu(model);
        const std::vector<Texture> out = gpu.decode(files);
        CHECK(out.size() == textures.size());
        for (std::size_t i = 0; i < out.size() && i < textures.size(); i++) CHECK(out[i].blocks == textures[i].blocks);
        std::printf("  %s: GPU decode bit-exact (%.3f ms of kernels)\n", format_name(format),
                    gpu.last_kernel_milliseconds());
        for (std::size_t i = 0; i + 1 < crafted.size(); i++) {
            try {
                gpu.decode(std::vector<std::vector<u8>>{crafted[i]});
            } catch (const Error&) {
            }
        }
        CHECK(throws([&] { gpu.decode(std::vector<std::vector<u8>>{crafted.back()}); }));
    }
}

void run(const char* name, const std::function<void()>& test) {
    std::printf("%s\n", name);
    const int before = g_failures;
    try {
        test();
    } catch (const std::exception& e) {
        std::printf("  FAILED: exception: %s\n", e.what());
        g_failures++;
    }
    if (g_failures == before) std::printf("  ok\n");
}

}  // namespace

int main() {
    run("bitstream", test_bitstream);
    run("rans", test_rans);
    run("count probability", test_count_probability);
    run("tables", test_tables);
    run("block formats", test_block_formats);
    for (Format f : {Format::BC1, Format::BC4, Format::BC5, Format::BC7})
        run((std::string("codec ") + format_name(f)).c_str(), [f] { test_codec(f); });
    if (!GpuDecoder::available()) std::printf("(no GPU: GPU decoder not tested)\n");
    std::printf(g_failures ? "%d check(s) failed\n" : "all tests passed\n", g_failures);
    return g_failures ? 1 : 0;
}
