# SPDX-License-Identifier: MIT
"""BC7 and BC1 blocks as per-block field arrays (exact inverses of each other), and DDS files."""
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import _tables

PART2 = np.array(_tables.PARTITION2, np.uint8).reshape(64, 16)
PART3 = np.array(_tables.PARTITION3, np.uint8).reshape(64, 16)
ANC2 = np.array(_tables.ANCHOR2, np.uint8)
ANC3A = np.array(_tables.ANCHOR3_FIRST, np.uint8)
ANC3B = np.array(_tables.ANCHOR3_SECOND, np.uint8)

# per mode: subsets, partition bits, rotation bits, index-selector bits, colour bits, alpha bits,
#           p-bit per endpoint, p-bit per subset, index bits, second index bits
MODES = {
    0: (3, 4, 0, 0, 4, 0, 1, 0, 3, 0),
    1: (2, 6, 0, 0, 6, 0, 0, 1, 3, 0),
    2: (3, 6, 0, 0, 5, 0, 0, 0, 2, 0),
    3: (2, 6, 0, 0, 7, 0, 1, 0, 2, 0),
    4: (1, 0, 2, 1, 5, 6, 0, 0, 2, 3),
    5: (1, 0, 2, 0, 7, 8, 0, 0, 2, 2),
    6: (1, 0, 0, 0, 7, 7, 1, 0, 4, 0),
    7: (2, 6, 0, 0, 5, 5, 1, 0, 2, 0),
}


def subset_map(mode, part):
    """Subset of each of the 16 texels for a BC7 mode and partition."""
    ns = MODES[mode][0]
    if ns == 1:
        return np.zeros(16, np.uint8)
    return (PART2 if ns == 2 else PART3)[part]


def anchors(mode, part):
    ns = MODES[mode][0]
    if ns == 1:
        return {0}
    if ns == 2:
        return {0, int(ANC2[part])}
    return {0, int(ANC3A[part]), int(ANC3B[part])}


def subset_tables():
    """(subsets, anchor) [8, 64, 16] int64 tables for the model."""
    sub = np.zeros((8, 64, 16), np.int64)
    anc = np.zeros((8, 64, 16), np.int64)
    for m in range(8):
        for p in range(64):
            if MODES[m][0] > 1 or p == 0:
                sub[m, p] = subset_map(m, p)
                for t in anchors(m, p):
                    anc[m, p, t] = 1
    return sub, anc


def _val(bits, off, n):
    b = bits[:, off:off + n].astype(np.uint32)
    return (b << np.arange(n, dtype=np.uint32)).sum(axis=1)


def _put(bits, off, n, v):
    v = np.asarray(v, np.uint32)
    bits[:, off:off + n] = ((v[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.uint8)


def parse_bc7(blocks):
    """BC7 blocks [n, 16] -> fields (int64): mode [n] (8 = reserved), part [n], rot [n] (rotation | selector << 2),
    E [n, 4, 6] endpoint values, P [n, 6] p-bits, I1 / I2 [n, 16] indices, raw [n, 16] (the bytes of reserved-mode
    blocks)."""
    n = len(blocks)
    bits = np.unpackbits(blocks, axis=1, bitorder="little")
    first8 = bits[:, :8]
    mode = np.where(first8.any(axis=1), first8.argmax(axis=1), 8).astype(np.uint8)
    F = dict(mode=mode, part=np.zeros(n, np.uint8), rot=np.zeros(n, np.uint8),
             E=np.zeros((n, 4, 6), np.uint8), P=np.zeros((n, 6), np.uint8),
             I1=np.zeros((n, 16), np.uint8), I2=np.zeros((n, 16), np.uint8),
             raw=np.where((mode == 8)[:, None], blocks, 0).astype(np.uint8))
    for m, (ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2) in MODES.items():
        rows = np.nonzero(mode == m)[0]
        if len(rows) == 0:
            continue
        b = bits[rows]
        off = m + 1
        part = _val(b, off, pb) if pb else np.zeros(len(rows), np.uint32)
        off += pb
        rot = _val(b, off, rb) if rb else np.zeros(len(rows), np.uint32)
        off += rb
        isel = _val(b, off, isb) if isb else np.zeros(len(rows), np.uint32)
        off += isb
        F["part"][rows] = part
        F["rot"][rows] = rot | (isel << 2)
        ne = 2 * ns
        for c in range(3):
            for e in range(ne):
                F["E"][rows, c, e] = _val(b, off, cb)
                off += cb
        if ab:
            for e in range(ne):
                F["E"][rows, 3, e] = _val(b, off, ab)
                off += ab
        npb = ne if epb else (ns if spb else 0)
        for k in range(npb):
            F["P"][rows, k] = b[:, off]
            off += 1
        idx_off = off
        for p in np.unique(part):
            sub = np.nonzero(part == p)[0]
            bb = b[sub]
            o = idx_off
            anc = anchors(m, int(p))
            for t in range(16):
                nb = ib - (t in anc)
                F["I1"][rows[sub], t] = _val(bb, o, nb)
                o += nb
            for t in range(16 if ib2 else 0):
                nb = ib2 - (t == 0)
                F["I2"][rows[sub], t] = _val(bb, o, nb)
                o += nb
            assert o == 128, (m, o)
    return {k: v.astype(np.int64) for k, v in F.items()}


def serialize_bc7(F):
    mode = F["mode"]
    n = len(mode)
    bits = np.zeros((n, 128), np.uint8)
    for m, (ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2) in MODES.items():
        rows = np.nonzero(mode == m)[0]
        if len(rows) == 0:
            continue
        b = np.zeros((len(rows), 128), np.uint8)
        b[:, m] = 1
        off = m + 1
        part = F["part"][rows].astype(np.uint32)
        if pb:
            _put(b, off, pb, part)
        off += pb
        if rb:
            _put(b, off, rb, F["rot"][rows] & 3)
        off += rb
        if isb:
            _put(b, off, isb, F["rot"][rows] >> 2)
        off += isb
        ne = 2 * ns
        for c in range(3):
            for e in range(ne):
                _put(b, off, cb, F["E"][rows, c, e])
                off += cb
        if ab:
            for e in range(ne):
                _put(b, off, ab, F["E"][rows, 3, e])
                off += ab
        npb = ne if epb else (ns if spb else 0)
        for k in range(npb):
            b[:, off] = F["P"][rows, k]
            off += 1
        idx_off = off
        for p in np.unique(part):
            sub = np.nonzero(part == p)[0]
            bb = b[sub]
            o = idx_off
            anc = anchors(m, int(p))
            for t in range(16):
                nb = ib - (t in anc)
                _put(bb, o, nb, F["I1"][rows[sub], t])
                o += nb
            for t in range(16 if ib2 else 0):
                nb = ib2 - (t == 0)
                _put(bb, o, nb, F["I2"][rows[sub], t])
                o += nb
            b[sub] = bb
        bits[rows] = b
    out = np.packbits(bits, axis=1, bitorder="little")
    bad = mode == 8
    out[bad] = F["raw"][bad].astype(np.uint8)
    return out


def parse_bc1(blocks):
    """BC1 blocks [n, 8] -> fields (int64): E [n, 3, 2] (R, G, B x colour 0 / 1), I [n, 16]."""
    c0 = blocks[:, 0].astype(np.uint16) | (blocks[:, 1].astype(np.uint16) << 8)
    c1 = blocks[:, 2].astype(np.uint16) | (blocks[:, 3].astype(np.uint16) << 8)
    E = np.zeros((len(blocks), 3, 2), np.int64)
    for e, c in enumerate((c0, c1)):
        E[:, 0, e] = c >> 11
        E[:, 1, e] = (c >> 5) & 63
        E[:, 2, e] = c & 31
    sel = blocks[:, 4:8].astype(np.uint32)
    word = sel[:, 0] | (sel[:, 1] << 8) | (sel[:, 2] << 16) | (sel[:, 3] << 24)
    I = ((word[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3).astype(np.int64)
    return dict(E=E, I=I)


def serialize_bc1(F):
    E = F["E"].astype(np.uint16)
    out = np.zeros((len(E), 8), np.uint8)
    for e in range(2):
        c = (E[:, 0, e] << 11) | (E[:, 1, e] << 5) | E[:, 2, e]
        out[:, 2 * e] = c & 255
        out[:, 2 * e + 1] = c >> 8
    word = (F["I"].astype(np.uint32) << (2 * np.arange(16, dtype=np.uint32))).sum(axis=1)
    for k in range(4):
        out[:, 4 + k] = (word >> (8 * k)) & 255
    return out


# ------------------------------------------------------------------------------------------------ DDS

@dataclass
class Texture:
    """One mip level: format "bc1" or "bc7", size in texels, and the blocks [n, 8 or 16] in raster order."""
    format: str
    width: int
    height: int
    blocks: np.ndarray
    srgb: bool = False

    @property
    def blocks_wide(self):
        return (self.width + 3) // 4

    @property
    def blocks_high(self):
        return (self.height + 3) // 4


BLOCK_BYTES = {"bc1": 8, "bc7": 16}
_DXGI = {70: ("bc1", False), 71: ("bc1", False), 72: ("bc1", True), 97: ("bc7", False), 98: ("bc7", False),
         99: ("bc7", True)}


def read_dds(path):
    """Top mip level of a BC1 or BC7 DDS file (legacy DXT1 or DX10 header)."""
    data = Path(path).read_bytes()
    if len(data) < 128 or data[:4] != b"DDS ":
        raise ValueError(f"{path}: not a DDS file")
    height, width = struct.unpack_from("<II", data, 12)
    fourcc = data[84:88]
    if fourcc == b"DXT1":
        fmt, srgb, header = "bc1", False, 128
    elif fourcc == b"DX10" and len(data) >= 148:
        dxgi = struct.unpack_from("<I", data, 128)[0]
        if dxgi not in _DXGI:
            raise ValueError(f"{path}: DXGI format {dxgi} is not BC1 or BC7")
        (fmt, srgb), header = _DXGI[dxgi], 148
    else:
        raise ValueError(f"{path}: not a BC1 or BC7 DDS file")
    bs = BLOCK_BYTES[fmt]
    n = ((width + 3) // 4) * ((height + 3) // 4)
    if len(data) < header + n * bs:
        raise ValueError(f"{path}: file too short")
    blocks = np.frombuffer(data, np.uint8, n * bs, header).reshape(n, bs).copy()
    return Texture(fmt, width, height, blocks, srgb)


def write_dds(path, tex):
    """Writes a single-level DDS file (DXT1 header for BC1, DX10 header for BC7)."""
    bs = BLOCK_BYTES[tex.format]
    size = tex.blocks_wide * tex.blocks_high * bs
    fourcc = b"DXT1" if tex.format == "bc1" else b"DX10"
    head = struct.pack("<4sIIIIIII44xII4sIIIIIIIIII", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000,
                       tex.height, tex.width, size, 0, 1, 32, 0x4, fourcc, 0, 0, 0, 0, 0, 0x1000, 0, 0, 0, 0)
    if tex.format == "bc7":
        head += struct.pack("<IIIII", 99 if tex.srgb else 98, 3, 0, 1, 0)
    Path(path).write_bytes(head + np.ascontiguousarray(tex.blocks, np.uint8).tobytes())
