// SPDX-License-Identifier: MIT
#include <cstring>
#include <fstream>
#include <iterator>

#include "common.hpp"

namespace bcmix {
namespace {

constexpr u32 kDdsMagic = 0x20534444;   // "DDS "
constexpr u32 kFourCcDx10 = 0x30315844;
constexpr int kHeaderBytes = 128;       // magic + DDS_HEADER
constexpr int kDx10Bytes = 20;

u32 load_u32(const u8* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | (static_cast<u32>(p[3]) << 24); }

void store_u32(u8* p, u32 v) {
    for (int i = 0; i < 4; i++) p[i] = static_cast<u8>(v >> (8 * i));
}

u32 fourcc(const char* s) { return load_u32(reinterpret_cast<const u8*>(s)); }

bool from_dxgi(u32 dxgi, Format& format, bool& srgb) {
    srgb = dxgi == 72 || dxgi == 99;
    switch (dxgi) {
        case 70: case 71: case 72: format = Format::BC1; return true;
        case 79: case 80: format = Format::BC4; return true;
        case 82: case 83: format = Format::BC5; return true;
        case 97: case 98: case 99: format = Format::BC7; return true;
        default: return false;
    }
}

u32 to_dxgi(Format format, bool srgb) {
    switch (format) {
        case Format::BC1: return srgb ? 72 : 71;
        case Format::BC4: return 80;
        case Format::BC5: return 83;
        case Format::BC7: return srgb ? 99 : 98;
    }
    fail("unknown format");
}

}  // namespace

const char* format_name(Format format) {
    switch (format) {
        case Format::BC1: return "bc1";
        case Format::BC4: return "bc4";
        case Format::BC5: return "bc5";
        case Format::BC7: return "bc7";
    }
    return "?";
}

Format parse_format(const std::string& name) {
    for (Format f : {Format::BC1, Format::BC4, Format::BC5, Format::BC7})
        if (name == format_name(f)) return f;
    fail("unknown format '" + name + "' (expected bc1, bc4, bc5 or bc7)");
}

std::size_t block_bytes(Format format) { return format == Format::BC1 || format == Format::BC4 ? 8 : 16; }

Texture read_dds(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open " + path);
    std::vector<u8> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (data.size() < kHeaderBytes || load_u32(data.data()) != kDdsMagic) fail(path + ": not a DDS file");

    Texture t;
    t.height = load_u32(&data[12]);
    t.width = load_u32(&data[16]);
    const u32 pixel_flags = load_u32(&data[80]);
    const u32 cc = load_u32(&data[84]);
    std::size_t offset = kHeaderBytes;
    bool known = false;
    if (cc == kFourCcDx10) {
        if (data.size() < kHeaderBytes + kDx10Bytes) fail(path + ": truncated DX10 header");
        known = from_dxgi(load_u32(&data[kHeaderBytes]), t.format, t.srgb);
        offset += kDx10Bytes;
    } else if (pixel_flags & 0x4) {   // DDPF_FOURCC
        known = true;
        if (cc == fourcc("DXT1")) t.format = Format::BC1;
        else if (cc == fourcc("ATI1") || cc == fourcc("BC4U")) t.format = Format::BC4;
        else if (cc == fourcc("ATI2") || cc == fourcc("BC5U")) t.format = Format::BC5;
        else known = false;
    }
    if (!known) fail(path + ": not BC1, BC4, BC5 or BC7 (UNORM / sRGB)");
    if (t.width == 0 || t.height == 0) fail(path + ": empty texture");

    const std::size_t bytes = static_cast<std::size_t>(t.blocks_wide()) * t.blocks_high() * block_bytes(t.format);
    if (data.size() < offset + bytes) fail(path + ": file is shorter than its top mip level");
    t.blocks.assign(data.begin() + offset, data.begin() + offset + bytes);
    return t;
}

void write_dds(const std::string& path, const Texture& t) {
    u8 header[kHeaderBytes + kDx10Bytes] = {};
    store_u32(header, kDdsMagic);
    store_u32(header + 4, 124);                    // dwSize
    store_u32(header + 8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000);   // CAPS, HEIGHT, WIDTH, PIXELFORMAT, LINEARSIZE
    store_u32(header + 12, t.height);
    store_u32(header + 16, t.width);
    store_u32(header + 20, static_cast<u32>(t.blocks.size()));
    store_u32(header + 76, 32);                    // ddspf.dwSize
    store_u32(header + 80, 0x4);                   // DDPF_FOURCC
    store_u32(header + 84, kFourCcDx10);
    store_u32(header + 108, 0x1000);               // DDSCAPS_TEXTURE
    store_u32(header + 128, to_dxgi(t.format, t.srgb));
    store_u32(header + 132, 3);                    // D3D10_RESOURCE_DIMENSION_TEXTURE2D
    store_u32(header + 140, 1);                    // arraySize

    std::ofstream out(path, std::ios::binary);
    if (!out) fail("cannot write " + path);
    out.write(reinterpret_cast<const char*>(header), sizeof header);
    out.write(reinterpret_cast<const char*>(t.blocks.data()), static_cast<std::streamsize>(t.blocks.size()));
    if (!out) fail("cannot write " + path);
}

}  // namespace bcmix
