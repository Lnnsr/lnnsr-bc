// SPDX-License-Identifier: MIT
//
// bcmix: lossless recompression of GPU block-compressed textures (BC1, BC4, BC5, BC7) with a context-mixing model
// whose decoder runs on the GPU.
//
//   Model model = Model::train(Format::BC7, training_textures);   // once per game / texture collection
//   std::vector<uint8_t> file = encode(texture, model);            // CPU
//   Texture back = decode(file, model);                            // CPU reference decoder
//   GpuDecoder gpu(model); auto textures = gpu.decode(files);      // GPU, many textures per call
//
// Errors (unreadable or corrupt input, a file coded with another model, CUDA failures) throw bcmix::Error; running
// out of memory throws std::bad_alloc.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bcmix {

namespace detail {
struct ModelAccess;
}

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class Format : std::uint8_t { BC1 = 1, BC4 = 4, BC5 = 5, BC7 = 7 };

const char* format_name(Format format);
Format parse_format(const std::string& name);       // "bc1", "bc4", "bc5" or "bc7"
std::size_t block_bytes(Format format);              // 8 for BC1 / BC4, 16 for BC5 / BC7

// One mip level as the GPU samples it: ceil(width / 4) x ceil(height / 4) blocks in raster order.
struct Texture {
    Format format = Format::BC7;
    bool srgb = false;   // BC1 / BC7 data meant to be sampled as sRGB (carried through, not used by the codec)
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> blocks;

    int blocks_wide() const { return static_cast<int>((width + 3) / 4); }
    int blocks_high() const { return static_cast<int>((height + 3) / 4); }
};

// Reads the top mip level of a DDS file (legacy FourCC or DX10 header); writes a single-level DDS file.
Texture read_dds(const std::string& path);
void write_dds(const std::string& path, const Texture& texture);

// Statistics trained on textures of one format: the static tables of the endpoint model, the ranking of its
// candidate predictors and prior frequency tables for the other symbols. Encoder and decoder must use the same
// model; compressed files record its id.
class Model {
public:
    // Trains on textures of `format` (typically a sample of one game's textures; threads = 0: all hardware
    // threads). Throws if there is no texture.
    static Model train(Format format, const std::vector<Texture>& textures, int threads = 0);
    static Model load(const std::string& path);
    void save(const std::string& path) const;

    Format format() const;
    std::uint64_t id() const;

    struct Data;   // opaque

private:
    friend struct detail::ModelAccess;
    explicit Model(std::shared_ptr<const Data> data) : data_(std::move(data)) {}
    std::shared_ptr<const Data> data_;
};

struct EncodeOptions {
    bool zstd_fallback = true;   // store a zstd stream instead when that is smaller
    int zstd_level = 19;
    int threads = 0;             // 0: all hardware threads
};

struct EncodeStats {
    std::size_t total_bytes = 0;
    std::size_t header_bytes = 0;    // header, stream sizes and frequency tables (with the zstd fallback: all)
    std::size_t pass1_bytes = 0;     // block headers and endpoints
    std::size_t pass2_bytes = 0;     // indices
    std::size_t copied_blocks = 0;   // blocks coded as copies of an earlier block
    bool zstd_fallback = false;      // the file holds a zstd stream
};

std::vector<std::uint8_t> encode(const Texture& texture, const Model& model, const EncodeOptions& options = {},
                                 EncodeStats* stats = nullptr);

// Reference decoder on the CPU (for testing and for machines without a GPU; threads = 0: all hardware threads).
Texture decode(const std::vector<std::uint8_t>& file, const Model& model, int threads = 0);

// Decodes many textures per call on the GPU, in batches that fit in half of the free GPU memory. Files that hold
// a zstd stream are decoded on the CPU. One GpuDecoder must not be used by several threads at once.
class GpuDecoder {
public:
    explicit GpuDecoder(const Model& model);
    ~GpuDecoder();
    GpuDecoder(const GpuDecoder&) = delete;
    GpuDecoder& operator=(const GpuDecoder&) = delete;

    std::vector<Texture> decode(const std::vector<std::vector<std::uint8_t>>& files);

    // GPU time of the last decode() call: per batch, from clearing the model state to the end of the last kernel
    // (the compressed data already in GPU memory), summed over the batches.
    float last_kernel_milliseconds() const;

    static bool available();   // false when built without CUDA or when no GPU is present

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace bcmix
