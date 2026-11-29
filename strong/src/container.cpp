// SPDX-License-Identifier: MIT
#include "container.hpp"

namespace bcmix {
namespace {

constexpr u32 kMagic = 0x584d4342;   // "BCMX"
constexpr u8 kVersion = 1;
constexpr u8 kFlagSrgb = 1, kFlagZstd = 2;

}  // namespace

void write_header(ByteWriter& out, const FileHeader& h) {
    out.u32_(kMagic);
    out.u8_(kVersion);
    out.u8_(static_cast<u8>(h.format));
    out.u8_(static_cast<u8>((h.srgb ? kFlagSrgb : 0) | (h.zstd ? kFlagZstd : 0)));
    out.u8_(0);
    out.u32_(h.width);
    out.u32_(h.height);
    out.u64_(h.model_id);
}

FileHeader read_header(ByteReader& in) {
    require(in.remaining() >= kFileHeaderBytes && in.u32_() == kMagic, "not a bcmix file");
    require(in.u8_() == kVersion, "unsupported bcmix file version");
    FileHeader h;
    const u8 format = in.u8_();
    require(format == 1 || format == 4 || format == 5 || format == 7, "corrupt file: unknown format");
    h.format = static_cast<Format>(format);
    const u8 flags = in.u8_();
    require((flags & ~(kFlagSrgb | kFlagZstd)) == 0 && in.u8_() == 0, "corrupt file: unknown flags");
    h.srgb = flags & kFlagSrgb;
    h.zstd = flags & kFlagZstd;
    h.width = in.u32_();
    h.height = in.u32_();
    require(h.width >= 1 && h.width <= kMaxDimension && h.height >= 1 && h.height <= kMaxDimension,
            "corrupt file: bad dimensions");
    h.model_id = in.u64_();
    require(!h.zstd || h.model_id == 0, "corrupt file: zstd payload with a model id");
    return h;
}

std::vector<u8> pack_payload(const std::vector<u8>& tables, const std::vector<std::vector<u8>>& streams) {
    ByteWriter out;
    out.varint(tables.size());
    for (const auto& s : streams) out.varint(s.size());
    out.bytes(tables);
    for (const auto& s : streams) out.bytes(s);
    return out.take();
}

PayloadView parse_payload(ByteReader& in, std::size_t streams) {
    PayloadView v;
    v.table_bytes = static_cast<std::size_t>(in.varint());
    v.ends.resize(streams);
    std::size_t total = 0;
    for (std::size_t i = 0; i < streams; i++) {
        const u64 size = in.varint();
        require(size <= in.remaining(), "corrupt file: bad stream size");
        total += static_cast<std::size_t>(size);
        v.ends[i] = total;
    }
    require(v.table_bytes <= in.remaining() && total == in.remaining() - v.table_bytes,
            "corrupt file: stream sizes do not match the file size");
    v.tables = in.take(v.table_bytes);
    v.stream_data = in.take(total);
    return v;
}

}  // namespace bcmix
