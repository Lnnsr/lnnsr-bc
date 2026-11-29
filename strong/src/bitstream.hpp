// SPDX-License-Identifier: MIT
// Byte and bit serialization for the container: little-endian integers, LEB128 varints and an LSB-first bit
// stream with Elias-gamma codes (used for the frequency tables).
#pragma once

#include <vector>

#include "common.hpp"

namespace bcmix {

class ByteWriter {
public:
    void u8_(u8 v) { out_.push_back(v); }
    void u16_(u16 v) { put(v, 2); }
    void u32_(u32 v) { put(v, 4); }
    void u64_(u64 v) { put(v, 8); }
    void varint(u64 v) {
        while (v >= 0x80) {
            out_.push_back(static_cast<u8>(v | 0x80));
            v >>= 7;
        }
        out_.push_back(static_cast<u8>(v));
    }
    void bytes(const std::vector<u8>& v) { out_.insert(out_.end(), v.begin(), v.end()); }
    std::size_t size() const { return out_.size(); }
    std::vector<u8> take() { return std::move(out_); }

private:
    void put(u64 v, int n) {
        for (int i = 0; i < n; i++) out_.push_back(static_cast<u8>(v >> (8 * i)));
    }
    std::vector<u8> out_;
};

class ByteReader {
public:
    ByteReader(const u8* data, std::size_t size) : p_(data), end_(data + size) {}
    u8 u8_() { return static_cast<u8>(get(1)); }
    u16 u16_() { return static_cast<u16>(get(2)); }
    u32 u32_() { return static_cast<u32>(get(4)); }
    u64 u64_() { return get(8); }
    u64 varint() {
        u64 v = 0;
        for (int shift = 0; shift < 64; shift += 7) {
            const u8 b = u8_();
            v |= static_cast<u64>(b & 0x7f) << shift;
            if (!(b & 0x80)) return v;
        }
        fail("corrupt file: bad varint");
    }
    const u8* take(std::size_t n) {
        require(static_cast<std::size_t>(end_ - p_) >= n, "corrupt file: truncated");
        const u8* q = p_;
        p_ += n;
        return q;
    }
    const u8* position() const { return p_; }
    std::size_t remaining() const { return static_cast<std::size_t>(end_ - p_); }

private:
    u64 get(int n) {
        const u8* q = take(n);
        u64 v = 0;
        for (int i = 0; i < n; i++) v |= static_cast<u64>(q[i]) << (8 * i);
        return v;
    }
    const u8* p_;
    const u8* end_;
};

class BitWriter {
public:
    void bit(int b) {
        if (fill_ == 0) out_.push_back(0);
        out_.back() |= static_cast<u8>((b & 1) << fill_);
        fill_ = (fill_ + 1) & 7;
    }
    // Elias gamma code of v >= 1: floor(log2 v) zeros, then v's bits from the most significant.
    void gamma(u32 v) {
        int n = 0;
        while ((v >> n) > 1) n++;
        for (int i = 0; i < n; i++) bit(0);
        for (int i = n; i >= 0; i--) bit(static_cast<int>(v >> i));
    }
    std::vector<u8> take() { return std::move(out_); }

private:
    std::vector<u8> out_;
    int fill_ = 0;
};

class BitReader {
public:
    BitReader(const u8* data, std::size_t size) : data_(data), size_(size) {}
    int bit() {
        require(pos_ < size_ * 8, "corrupt file: truncated bit stream");
        const int b = (data_[pos_ >> 3] >> (pos_ & 7)) & 1;
        pos_++;
        return b;
    }
    u32 gamma() {
        int n = 0;
        while (bit() == 0) require(++n < 32, "corrupt file: bad gamma code");
        u32 v = 1;
        for (int i = 0; i < n; i++) v = (v << 1) | static_cast<u32>(bit());
        return v;
    }

private:
    const u8* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
};

}  // namespace bcmix
