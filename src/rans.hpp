// SPDX-License-Identifier: MIT
// rANS coders (Duda 2013). Pass-1 streams renormalize byte-wise with a 32-bit state in [2^23, 2^31); symbols are
// coded with 12-bit frequencies, raw values with frequency 1 at their own bit width. Pass-2 streams renormalize
// 16 bits at a time with a state in [2^16, 2^32) and 10-bit frequencies. Encoders run on the CPU in reverse
// symbol order; decoders are BCMIX_HD structs used by both the CPU reference decoder and the GPU kernels.
#pragma once

#include <algorithm>
#include <vector>

#include "common.hpp"

namespace bcmix::rans {

constexpr int kScale1 = 12;
constexpr u32 kTotal1 = 1u << kScale1;
constexpr u32 kLow1 = 1u << 23;

constexpr int kScale2 = 10;
constexpr u32 kTotal2 = 1u << kScale2;
constexpr u32 kLow2 = 1u << 16;

struct Symbol {
    u16 start;
    u16 freq;
    u8 scale;
};

// Pass-1 encoder: collects symbols, then writes the stream (initial state first, big-endian).
class ByteEncoder {
public:
    void put(u32 start, u32 freq, int scale) {
        symbols_.push_back({static_cast<u16>(start), static_cast<u16>(freq), static_cast<u8>(scale)});
    }
    void put_bit(int p1, int bit) {   // p1 = P(bit = 1) in units of 1 / kTotal1
        const u32 f0 = kTotal1 - static_cast<u32>(p1);
        if (bit) put(f0, static_cast<u32>(p1), kScale1);
        else put(0, f0, kScale1);
    }
    std::vector<u8> finish() const {
        std::vector<u8> out;
        u32 x = kLow1;
        for (std::size_t i = symbols_.size(); i-- > 0;) {
            const Symbol& s = symbols_[i];
            const u64 limit = static_cast<u64>((kLow1 >> s.scale) << 8) * s.freq;
            while (x >= limit) {
                out.push_back(static_cast<u8>(x));
                x >>= 8;
            }
            x = ((x / s.freq) << s.scale) + (x % s.freq) + s.start;
        }
        for (int k = 0; k < 4; k++) {
            out.push_back(static_cast<u8>(x));
            x >>= 8;
        }
        std::reverse(out.begin(), out.end());
        return out;
    }

private:
    std::vector<Symbol> symbols_;
};

// Pass-2 encoder; a symbol is (freq << 16) | start with kScale2-bit frequencies.
class WordEncoder {
public:
    void put(u32 freq_start) { symbols_.push_back(freq_start); }
    std::vector<u8> finish() const {
        std::vector<u16> words;
        u32 x = kLow2;
        for (std::size_t i = symbols_.size(); i-- > 0;) {
            const u32 freq = symbols_[i] >> 16, start = symbols_[i] & 0xffff;
            const u64 limit = static_cast<u64>((kLow2 >> kScale2) << 16) * freq;
            if (x >= limit) {
                words.push_back(static_cast<u16>(x));
                x >>= 16;
            }
            x = ((x / freq) << kScale2) + (x % freq) + start;
        }
        words.push_back(static_cast<u16>(x));
        words.push_back(static_cast<u16>(x >> 16));
        std::reverse(words.begin(), words.end());
        std::vector<u8> out;
        out.reserve(words.size() * 2);
        for (u16 w : words) {
            out.push_back(static_cast<u8>(w));
            out.push_back(static_cast<u8>(w >> 8));
        }
        return out;
    }

private:
    std::vector<u32> symbols_;
};

// Decoders read their stream through `next`, which returns zeros past the end, and start from a state in the
// range the encoder guarantees. A corrupt file therefore decodes to wrong blocks, but never reads outside its
// buffer and never stalls: from a state in range, every step leaves the state in range.
struct ByteDecoder {
    u32 x = 0;
    const u8* p = nullptr;
    const u8* end = nullptr;

    BCMIX_HD u32 next() { return p < end ? *p++ : 0; }
    BCMIX_HD void init(const u8* begin, const u8* stream_end) {
        p = begin;
        end = stream_end;
        x = 0;
        for (int i = 0; i < 4; i++) x = (x << 8) | next();
        if (x < kLow1 || x >= kLow1 << 8) x = kLow1;   // a valid stream starts in [2^23, 2^31)
    }
    BCMIX_HD u32 slot(int scale) const { return x & ((1u << scale) - 1); }
    BCMIX_HD void consume(u32 start, u32 freq, int scale) {
        x = freq * (x >> scale) + slot(scale) - start;
        while (x < kLow1) x = (x << 8) | next();
    }
    BCMIX_HD int get_bit(int p1) {
        const u32 f0 = kTotal1 - static_cast<u32>(p1);
        const int bit = slot(kScale1) >= f0;
        if (bit) consume(f0, static_cast<u32>(p1), kScale1);
        else consume(0, f0, kScale1);
        return bit;
    }
    BCMIX_HD u32 get_raw(int bits) {
        const u32 v = slot(bits);
        consume(v, 1, bits);
        return v;
    }
};

struct WordDecoder {
    u32 x = 0;
    const u8* p = nullptr;
    const u8* end = nullptr;

    BCMIX_HD u32 next() {
        if (end - p < 2) {
            p = end;
            return 0;
        }
        const u32 w = p[0] | (static_cast<u32>(p[1]) << 8);
        p += 2;
        return w;
    }
    BCMIX_HD void init(const u8* begin, const u8* stream_end) {
        p = begin;
        end = stream_end;
        const u32 high = next();
        x = (high << 16) | next();
        if (x < kLow2) x = kLow2;   // a valid stream starts in [2^16, 2^32)
    }
    BCMIX_HD u32 slot() const { return x & (kTotal2 - 1); }
    BCMIX_HD void consume(u32 start, u32 freq) {
        x = freq * (x >> kScale2) + slot() - start;
        if (x < kLow2) x = (x << 16) | next();
    }
};

}  // namespace bcmix::rans
