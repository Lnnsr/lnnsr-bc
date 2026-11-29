// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "bcmix/bcmix.hpp"

// Functions marked BCMIX_HD are compiled for the CPU and, in CUDA translation units, for the GPU. The coding model
// is written once with them, so the encoder and both decoders evaluate exactly the same code.
#if defined(__CUDACC__)
#define BCMIX_HD __host__ __device__
#else
#define BCMIX_HD
#endif

namespace bcmix {

using u8 = std::uint8_t;
using i16 = std::int16_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

[[noreturn]] inline void fail(const std::string& message) { throw Error(message); }

inline void require(bool condition, const char* message) {
    if (!condition) fail(message);
}
inline void require(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

// Stream layout shared by every codec. Pass 1 (block headers and endpoints) splits a texture into bands of
// kPass1Band block rows, one GPU warp each, and each block row into segments of kSegment blocks; every (row,
// segment) has its own rANS stream and every (band, segment) its own adaptive model state. Pass 2 (indices) has
// one stream per texel row and independent bands of kPass2Band texel rows.
constexpr int kWarp = 32;
constexpr int kPass1Band = 32;
constexpr int kSegment = 512;
constexpr int kPass2Band = 16;

BCMIX_HD inline int segments_per_row(int blocks_wide) { return (blocks_wide + kSegment - 1) / kSegment; }

}  // namespace bcmix
