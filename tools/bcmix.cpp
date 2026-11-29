// SPDX-License-Identifier: MIT
// bcmix command-line tool: train a model, encode / decode textures, and benchmark against zstd.
#include <zstd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "bcmix/bcmix.hpp"

namespace fs = std::filesystem;
using bcmix::Format;
using bcmix::Texture;

namespace {

const char* kUsage =
    "usage:\n"
    "  bcmix train  -f bc1|bc4|bc5|bc7 -o MODEL [-t THREADS] FILE.dds...\n"
    "      Trains a model on textures of one format (e.g. a sample of one game's textures).\n"
    "  bcmix encode -m MODEL [-o DIR] [-t THREADS] [--no-zstd] FILE.dds...\n"
    "      Writes FILE.bcmx for every input (into DIR if given).\n"
    "  bcmix decode -m MODEL [-o DIR] [-t THREADS] [--cpu] FILE.bcmx...\n"
    "      Writes FILE.dds for every input; decodes on the GPU unless --cpu or no GPU is available.\n"
    "  bcmix bench  -m MODEL [-r REPEATS] [-t THREADS] [--no-zstd] [--csv FILE] FILE.dds...\n"
    "      Encodes the files, checks that they decode bit-exactly, and compares sizes and speed with zstd -19.\n";

struct Args {
    std::string command, model, output, format, csv;
    int threads = 0, repeats = 5;
    bool cpu = false, zstd = true;
    std::vector<std::string> files;
};

[[noreturn]] void usage_error(const std::string& message) {
    std::fprintf(stderr, "bcmix: %s\n\n%s", message.c_str(), kUsage);
    std::exit(2);
}

Args parse_args(int argc, char** argv) {
    if (argc < 2) usage_error("no command");
    Args a;
    a.command = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string s = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage_error("missing value after " + s);
            return argv[++i];
        };
        if (s == "-m") a.model = value();
        else if (s == "-o") a.output = value();
        else if (s == "-f") a.format = value();
        else if (s == "-t") a.threads = std::stoi(value());
        else if (s == "-r") a.repeats = std::max(1, std::stoi(value()));
        else if (s == "--csv") a.csv = value();
        else if (s == "--cpu") a.cpu = true;
        else if (s == "--no-zstd") a.zstd = false;
        else if (!s.empty() && s[0] == '-') usage_error("unknown option " + s);
        else a.files.push_back(s);
    }
    if (a.files.empty()) usage_error("no input files");
    return a;
}

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw bcmix::Error("cannot open " + path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::string& path, const std::vector<std::uint8_t>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) throw bcmix::Error("cannot write " + path);
}

std::string output_path(const std::string& input, const std::string& dir, const char* extension) {
    fs::path p = fs::path(input).replace_extension(extension);
    return dir.empty() ? p.string() : (fs::path(dir) / p.filename()).string();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int train(const Args& a) {
    if (a.format.empty() || a.output.empty()) usage_error("train needs -f and -o");
    const Format format = bcmix::parse_format(a.format);
    std::vector<Texture> textures;
    for (const std::string& f : a.files) {
        Texture t = bcmix::read_dds(f);
        if (t.format != format) {
            std::fprintf(stderr, "skipping %s: %s, not %s\n", f.c_str(), bcmix::format_name(t.format), a.format.c_str());
            continue;
        }
        textures.push_back(std::move(t));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bcmix::Model model = bcmix::Model::train(format, textures, a.threads);
    model.save(a.output);
    std::printf("trained a %s model on %zu textures in %.1f s: %s (id %016llx)\n", a.format.c_str(), textures.size(),
                seconds_since(t0), a.output.c_str(), static_cast<unsigned long long>(model.id()));
    return 0;
}

int encode(const Args& a) {
    if (a.model.empty()) usage_error("encode needs -m");
    const bcmix::Model model = bcmix::Model::load(a.model);
    bcmix::EncodeOptions options;
    options.zstd_fallback = a.zstd;
    options.threads = a.threads;
    for (const std::string& f : a.files) {
        const Texture t = bcmix::read_dds(f);
        bcmix::EncodeStats stats;
        const auto file = bcmix::encode(t, model, options, &stats);
        const std::string out = output_path(f, a.output, ".bcmx");
        write_file(out, file);
        std::printf("%s: %zu -> %zu bytes (%.3f bits per texel)%s\n", out.c_str(), t.blocks.size(), file.size(),
                    8.0 * file.size() / (16.0 * t.blocks_wide() * t.blocks_high()), stats.zstd_fallback ? ", zstd" : "");
    }
    return 0;
}

int decode(const Args& a) {
    if (a.model.empty()) usage_error("decode needs -m");
    const bcmix::Model model = bcmix::Model::load(a.model);
    std::vector<std::vector<std::uint8_t>> files;
    for (const std::string& f : a.files) files.push_back(read_file(f));
    std::vector<Texture> textures;
    if (!a.cpu && bcmix::GpuDecoder::available()) {
        bcmix::GpuDecoder gpu(model);
        textures = gpu.decode(files);
    } else {
        for (const auto& file : files) textures.push_back(bcmix::decode(file, model, a.threads));
    }
    for (std::size_t i = 0; i < textures.size(); i++) {
        const std::string out = output_path(a.files[i], a.output, ".dds");
        bcmix::write_dds(out, textures[i]);
        std::printf("%s\n", out.c_str());
    }
    return 0;
}

int bench(const Args& a) {
    if (a.model.empty()) usage_error("bench needs -m");
    const bcmix::Model model = bcmix::Model::load(a.model);
    bcmix::EncodeOptions options;
    options.zstd_fallback = a.zstd;
    options.threads = a.threads;
    FILE* csv = a.csv.empty() ? nullptr : std::fopen(a.csv.c_str(), "w");
    if (!a.csv.empty() && !csv) throw bcmix::Error("cannot write " + a.csv);
    if (csv) std::fprintf(csv, "file,format,width,height,bytes,zstd19,bcmix,pass1,pass2,overhead,zstd_fallback\n");

    std::vector<Texture> textures;
    std::vector<std::vector<std::uint8_t>> files, zstd_files;
    double texels = 0, raw = 0, ours = 0, zstd = 0, encode_seconds = 0;
    for (const std::string& f : a.files) {
        Texture t = bcmix::read_dds(f);
        if (t.format != model.format()) {
            std::fprintf(stderr, "skipping %s: %s, the model is %s\n", f.c_str(), bcmix::format_name(t.format),
                         bcmix::format_name(model.format()));
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bcmix::EncodeStats s;
        std::vector<std::uint8_t> file = bcmix::encode(t, model, options, &s);
        encode_seconds += seconds_since(t0);
        std::vector<std::uint8_t> z(ZSTD_compressBound(t.blocks.size()));
        const std::size_t z_size = ZSTD_compress(z.data(), z.size(), t.blocks.data(), t.blocks.size(), 19);
        if (ZSTD_isError(z_size)) throw bcmix::Error(std::string("zstd: ") + ZSTD_getErrorName(z_size));
        z.resize(z_size);
        texels += 16.0 * t.blocks_wide() * t.blocks_high();
        raw += static_cast<double>(t.blocks.size());
        ours += static_cast<double>(file.size());
        zstd += static_cast<double>(z.size());
        if (csv)
            std::fprintf(csv, "%s,%s,%u,%u,%zu,%zu,%zu,%zu,%zu,%zu,%d\n", fs::path(f).filename().string().c_str(),
                         bcmix::format_name(t.format), t.width, t.height, t.blocks.size(), z.size(), file.size(),
                         s.pass1_bytes, s.pass2_bytes, s.header_bytes, s.zstd_fallback ? 1 : 0);
        textures.push_back(std::move(t));
        files.push_back(std::move(file));
        zstd_files.push_back(std::move(z));
    }
    if (csv) std::fclose(csv);
    if (textures.empty()) throw bcmix::Error("no texture of the model's format");
    std::printf("%zu %s textures, %.1f MB: bcmix %.4f bpp, zstd -19 %.4f bpp (%+.2f%%), raw %.1f bpp; encoded in %.1f s\n",
                textures.size(), bcmix::format_name(model.format()), raw / 1e6, 8 * ours / texels, 8 * zstd / texels,
                100 * (ours - zstd) / zstd, 8 * raw / texels, encode_seconds);

    bool exact = true;
    if (bcmix::GpuDecoder::available()) {
        bcmix::GpuDecoder gpu(model);
        float best_ms = 1e30f;
        double best_total = 1e30;
        for (int r = 0; r <= a.repeats; r++) {   // r = 0 warms up
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<Texture> out = gpu.decode(files);
            const double total = seconds_since(t0);
            if (r == 0)
                for (std::size_t i = 0; i < out.size(); i++) exact &= out[i].blocks == textures[i].blocks;
            else {
                best_ms = std::min(best_ms, gpu.last_kernel_milliseconds());
                best_total = std::min(best_total, total);
            }
        }
        std::printf("GPU decode: %.2f ms of kernels = %.2f GB/s of texture data (%.1f ms with transfers)\n", best_ms,
                    raw / (best_ms * 1e6), best_total * 1e3);
    } else {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < files.size(); i++)
            exact &= bcmix::decode(files[i], model, a.threads).blocks == textures[i].blocks;
        std::printf("CPU decode (no GPU): %.2f s\n", seconds_since(t0));
    }
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    double zstd_seconds = 1e30;
    for (int r = 0; r < a.repeats; r++) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < zstd_files.size(); i++) {
            std::vector<std::uint8_t> out(textures[i].blocks.size());
            ZSTD_decompressDCtx(dctx, out.data(), out.size(), zstd_files[i].data(), zstd_files[i].size());
        }
        zstd_seconds = std::min(zstd_seconds, seconds_since(t0));
    }
    ZSTD_freeDCtx(dctx);
    std::printf("zstd decode (1 CPU thread): %.2f GB/s\n", raw / (zstd_seconds * 1e9));
    std::printf(exact ? "all files decode bit-exactly\n" : "DECODE MISMATCH\n");
    return exact ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse_args(argc, argv);
        if (a.command == "train") return train(a);
        if (a.command == "encode") return encode(a);
        if (a.command == "decode") return decode(a);
        if (a.command == "bench") return bench(a);
        usage_error("unknown command " + a.command);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bcmix: %s\n", e.what());
        return 1;
    }
}
