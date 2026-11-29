// SPDX-License-Identifier: MIT
// Reading and writing the compressed file format, specified in docs/format.md: a 24-byte header, then a zstd
// frame or a model payload (table section and rANS streams).
#pragma once

#include <vector>

#include "bitstream.hpp"
#include "common.hpp"

namespace bcmix {

constexpr std::size_t kFileHeaderBytes = 24;
constexpr u32 kMaxDimension = 65536;

struct FileHeader {
    Format format = Format::BC7;
    bool srgb = false;
    bool zstd = false;
    u32 width = 0, height = 0;
    u64 model_id = 0;

    int blocks_wide() const { return static_cast<int>((width + 3) / 4); }
    int blocks_high() const { return static_cast<int>((height + 3) / 4); }
    int pass1_streams() const { return blocks_high() * segments_per_row(blocks_wide()); }
    int pass2_streams() const { return 4 * blocks_high(); }
};

void write_header(ByteWriter& out, const FileHeader& h);
FileHeader read_header(ByteReader& in);

// Streams in file order: pass 1, then pass 2.
std::vector<u8> pack_payload(const std::vector<u8>& tables, const std::vector<std::vector<u8>>& streams);

// A parsed model payload; pointers into the file.
struct PayloadView {
    const u8* tables = nullptr;
    std::size_t table_bytes = 0;
    const u8* stream_data = nullptr;   // all streams, contiguous
    std::vector<std::size_t> ends;     // end of stream i relative to stream_data; it starts at the end of i - 1

    const u8* begin(std::size_t i) const { return stream_data + (i ? ends[i - 1] : 0); }
    const u8* end(std::size_t i) const { return stream_data + ends[i]; }
    std::size_t stream_bytes() const { return ends.empty() ? 0 : ends.back(); }
};

PayloadView parse_payload(ByteReader& in, std::size_t streams);

namespace detail {
// Decodes a file on the CPU. `model` may be nullptr for a file with a zstd payload.
Texture decode_file(const std::vector<u8>& file, const Model* model, int threads);
}  // namespace detail

}  // namespace bcmix
