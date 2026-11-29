# SPDX-License-Identifier: MIT
"""Models, the compressed file format, and estimate / encode / decode of one texture."""
import hashlib
import struct

import numpy as np

from . import model as M
from .bc import BLOCK_BYTES, Texture, parse_bc1, parse_bc7, serialize_bc1, serialize_bc7, subset_tables
from .rangecoder import new_decoder, new_encoder, rc_finish

MAGIC = b"LNMX"
VERSION = 1
FORMAT_CODES = {"bc1": 1, "bc7": 7}
FORMAT_NAMES = {v: k for k, v in FORMAT_CODES.items()}
HEADER = struct.Struct("<4sBBBxIIQI4x")   # magic, version, format, flags, width, height, model id, chunk rows
FLAG_SRGB = 1
MAX_DIMENSION = 1 << 16
PRIOR_MAX = 256.0       # trained counts are scaled down to this total per context, so that they keep adapting
PRIOR_MIXER_COUNT = 30  # cap of the trained endpoint-mixer slot counts
SUB, ANC = subset_tables()


class Error(ValueError):
    """A corrupt or unsupported file, or a file coded with another model."""


def _shapes(fmt):
    return M.SHAPES_BC7 if fmt == "bc7" else M.SHAPES_BC1


def _fields(fmt):
    return M.FIELDS_BC7 if fmt == "bc7" else M.FIELDS_BC1


class Model:
    """Statistics for one format: adaptive frequency tables and the endpoint mixer (tables, counts, weights). A
    trained model starts every texture (or chunk) from statistics learned on training textures; a cold model starts
    from nothing. Encoder and decoder must use the same model; compressed files record its id."""

    def __init__(self, fmt, tables, ecm, trained):
        if fmt not in FORMAT_CODES:
            raise Error(f"unsupported format {fmt!r}")
        self.format = fmt
        self.tables = tables            # name -> float64 [contexts, alphabet]
        self.ecm = ecm                  # (CT float32, CN uint8, MW float64, OFF bool)
        self.trained = trained
        self.ecm_bits = int(np.log2(ecm[0].shape[1]))
        self.id = self._compute_id()

    # ---- construction
    @classmethod
    def cold(cls, fmt, ecm_bits=M.E_BITS, off=None):
        tables = {k: np.zeros(s, np.float64) for k, s in _shapes(fmt).items()}
        return cls(fmt, tables, M.new_ecm(ecm_bits, off), trained=False)

    @classmethod
    def train(cls, fmt, textures, ecm_bits=M.E_BITS, off=None, progress=None):
        """Trains on the textures in the given order (the result depends on it: the command-line tool sorts them
        by file name)."""
        work = cls.cold(fmt, ecm_bits, off)
        tables, ecm = work.tables, work.ecm
        rc, buf = new_encoder(1)
        n = 0
        for tex in textures:
            if tex.format != fmt:
                raise Error(f"training texture is {tex.format}, the model is {fmt}")
            _run(fmt, _parse(tex), tex.blocks_wide, tables, ecm, True, 0, M.OP_COST, rc, buf)
            n += 1
            if progress:
                progress(n)
        if n == 0:
            raise Error("no training texture")
        prior = {}
        for k, f in tables.items():
            tot = f.sum(axis=1, keepdims=True)
            scale = np.where(tot > PRIOR_MAX, PRIOR_MAX / np.maximum(tot, 1e-9), 1.0)
            prior[k] = f * scale
        CT, CN, MW, OFF = ecm
        return cls(fmt, prior, (CT.copy(), np.minimum(CN, PRIOR_MIXER_COUNT).astype(np.uint8), MW.copy(), OFF.copy()),
                   trained=True)

    # ---- files
    def save(self, path):
        arrays = {f"t_{k}": v for k, v in self.tables.items()}
        CT, CN, MW, OFF = self.ecm
        np.savez_compressed(path, format=np.array(self.format), trained=np.array(self.trained), id=np.array(self.id),
                            ecm_ct=CT, ecm_cn=CN, ecm_mw=MW, ecm_off=OFF, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            fmt = str(z["format"])
            tables = {k: z[f"t_{k}"].astype(np.float64) for k in _shapes(fmt)}
            ecm = (z["ecm_ct"].astype(np.float32), z["ecm_cn"].astype(np.uint8), z["ecm_mw"].astype(np.float64),
                   z["ecm_off"].astype(np.bool_))
            model = cls(fmt, tables, ecm, bool(z["trained"]))
            if model.id != int(z["id"]):
                raise Error(f"{path}: model file is damaged (id mismatch)")
        return model

    def _compute_id(self):
        h = hashlib.blake2b(digest_size=8)
        h.update(b"LNNSR-max model v1")
        h.update(bytes([FORMAT_CODES[self.format], self.ecm_bits, int(self.trained)]))
        h.update(np.ascontiguousarray(self.ecm[3]).tobytes())
        if self.trained:
            for k in _shapes(self.format):
                h.update(np.ascontiguousarray(self.tables[k]).tobytes())
            for a in self.ecm[:3]:
                h.update(np.ascontiguousarray(a).tobytes())
        return int.from_bytes(h.digest(), "little") or 1

    def fresh(self, work=None):
        """Working copies of the statistics for one coding pass. With `work` (an earlier result of fresh), the
        copies are written into its arrays: that saves allocating 50 MB per pass, which dominates small chunks."""
        if work is None:
            return {k: v.copy() for k, v in self.tables.items()}, tuple(a.copy() for a in self.ecm)
        tables, ecm = work
        for k, v in self.tables.items():
            np.copyto(tables[k], v)
        for a, b in zip(ecm, self.ecm):
            np.copyto(a, b)
        return work


# ------------------------------------------------------------------------------------------------ passes

def _parse(tex):
    return parse_bc7(tex.blocks) if tex.format == "bc7" else parse_bc1(tex.blocks)


def _empty_fields(fmt, n):
    if fmt == "bc7":
        return dict(mode=np.zeros(n, np.int64), part=np.zeros(n, np.int64), rot=np.zeros(n, np.int64),
                    E=np.zeros((n, 4, 6), np.int64), P=np.zeros((n, 6), np.int64), I1=np.zeros((n, 16), np.int64),
                    I2=np.zeros((n, 16), np.int64), raw=np.zeros((n, 16), np.int64))
    return dict(E=np.zeros((n, 3, 2), np.int64), I=np.zeros((n, 16), np.int64))


def _run(fmt, F, bw, t, ecm, update, use_dict, op, rc, buf):
    CT, CN, MW, OFF = ecm
    if fmt == "bc7":
        return M.code_bc7(F["mode"], F["part"], F["rot"], F["E"], F["P"], F["I1"], F["I2"], F["raw"], bw, SUB, ANC,
                          t["mode"], t["part"], t["rot"], t["pbit"], t["idx"], t["idx2"], t["dict"], t["idict"],
                          update, use_dict, CT, CN, MW, OFF, op, rc, buf)
    return M.code_bc1(F["E"], F["I"], bw, t["idx"], t["dict"], t["idict"], update, use_dict, CT, CN, MW, OFF, op,
                      rc, buf)


def _chunks(n, bw, chunk_rows):
    per = n if chunk_rows <= 0 else chunk_rows * bw
    return [(s, min(n, s + per)) for s in range(0, n, per)]


def _slice(F, s, e):
    return {k: v[s:e] for k, v in F.items()}


def _dict_field(fmt):
    return 7 if fmt == "bc7" else 2


def estimate(tex, model, chunk_rows=0):
    """Ideal code length in bits per field (model.FIELDS_*), summed over the chunks, as the paper's estimates: for
    every chunk the cheaper of the two dictionary settings plus 1 bit for the choice."""
    _check(tex, model)
    F = _parse(tex)
    bw = tex.blocks_wide
    rc, buf = new_encoder(1)
    total = np.zeros(len(_fields(tex.format)))
    work = None
    for s, e in _chunks(len(tex.blocks), bw, chunk_rows):
        C = _slice(F, s, e)
        work = model.fresh(work)
        a = _run(tex.format, C, bw, *work, True, 1, M.OP_COST, rc, buf)
        work = model.fresh(work)
        b = _run(tex.format, C, bw, *work, True, 2, M.OP_COST, rc, buf)
        best = (a if a.sum() < b.sum() else b).copy()
        best[_dict_field(tex.format)] += 1.0
        total += best
    return total


def _encode_chunk(fmt, C, bw, model, use_dict, raw_bytes, work=None):
    capacity = 2 * raw_bytes + 4096
    while True:
        rc, buf = new_encoder(capacity)
        bits = _run(fmt, C, bw, *model.fresh(work), True, use_dict, M.OP_ENCODE, rc, buf)
        if rc[5] == M.ERR_COLLISION:
            raise Error("two different blocks have the same dictionary key (64-bit hash collision)")
        size = rc_finish(rc, buf)
        if rc[5] == 0:
            return bytes(buf[:size]), bits
        capacity *= 4


def _write_varint(out, v):
    while True:
        byte = v & 0x7F
        v >>= 7
        out.append(byte | (0x80 if v else 0))
        if not v:
            return


def _read_varint(data, pos):
    v = 0
    shift = 0
    while True:
        if pos >= len(data) or shift > 56:
            raise Error("corrupt file: bad chunk size")
        byte = data[pos]
        pos += 1
        v |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return v, pos


def encode(tex, model, chunk_rows=0, stats=None):
    """Compressed file (bytes). Every chunk is coded with both dictionary settings and the smaller stream is kept.
    stats, if a dict, receives the ideal bits per field of the kept streams and the dictionary choices."""
    _check(tex, model)
    F = _parse(tex)
    bw = tex.blocks_wide
    bs = BLOCK_BYTES[tex.format]
    payloads = []
    ideal = np.zeros(len(_fields(tex.format)))
    choices = []
    work = model.fresh()
    for s, e in _chunks(len(tex.blocks), bw, chunk_rows):
        C = _slice(F, s, e)
        a, bits_a = _encode_chunk(tex.format, C, bw, model, 1, (e - s) * bs, work)
        b, bits_b = _encode_chunk(tex.format, C, bw, model, 2, (e - s) * bs, work)
        mode, data, bits = (1, a, bits_a) if len(a) < len(b) else (2, b, bits_b)
        payloads.append(bytes([mode]) + data)
        ideal += bits
        ideal[_dict_field(tex.format)] += 1.0
        choices.append(mode)
    out = bytearray(HEADER.pack(MAGIC, VERSION, FORMAT_CODES[tex.format], FLAG_SRGB if tex.srgb else 0, tex.width,
                                tex.height, model.id, max(0, chunk_rows)))
    for p in payloads:
        _write_varint(out, len(p))
    for p in payloads:
        out += p
    if stats is not None:
        stats["ideal_bits"] = ideal
        stats["dictionary"] = choices
    return bytes(out)


def read_header(data):
    if len(data) < HEADER.size:
        raise Error("not an LNNSR-max file")
    magic, version, fmt, flags, width, height, model_id, chunk_rows = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise Error("not an LNNSR-max file")
    if version != VERSION:
        raise Error(f"unsupported file version {version}")
    if fmt not in FORMAT_NAMES or flags & ~FLAG_SRGB:
        raise Error("corrupt file: bad format or flags")
    if not (1 <= width <= MAX_DIMENSION and 1 <= height <= MAX_DIMENSION):
        raise Error("corrupt file: bad dimensions")
    return dict(format=FORMAT_NAMES[fmt], srgb=bool(flags & FLAG_SRGB), width=width, height=height,
                model_id=model_id, chunk_rows=chunk_rows)


def decode(data, model):
    """Texture of a compressed file. Raises Error for a corrupt file or a file coded with another model."""
    data = bytes(data)
    h = read_header(data)
    if h["format"] != model.format or h["model_id"] != model.id:
        raise Error("the file was coded with a different model")
    fmt, bw = h["format"], (h["width"] + 3) // 4
    n = bw * ((h["height"] + 3) // 4)
    chunks = _chunks(n, bw, h["chunk_rows"])
    pos = HEADER.size
    sizes = []
    for _ in chunks:
        size, pos = _read_varint(data, pos)
        sizes.append(size)
    if pos + sum(sizes) != len(data) or min(sizes) < 1:
        raise Error("corrupt file: chunk sizes do not match the file size")
    F = _empty_fields(fmt, n)
    work = model.fresh()
    for (s, e), size in zip(chunks, sizes):
        mode = data[pos]
        if mode not in (1, 2):
            raise Error("corrupt file: bad dictionary setting")
        rc, buf = new_decoder(np.frombuffer(data, np.uint8, size - 1, pos + 1).copy())
        _run(fmt, _slice(F, s, e), bw, *model.fresh(work), True, mode, M.OP_DECODE, rc, buf)
        if rc[5] != 0:
            raise Error("corrupt file")
        pos += size
    blocks = serialize_bc7(F) if fmt == "bc7" else serialize_bc1(F)
    return Texture(fmt, h["width"], h["height"], blocks, h["srgb"])


def _check(tex, model):
    if tex.format != model.format:
        raise Error(f"the texture is {tex.format}, the model is {model.format}")
    if not (1 <= tex.width <= MAX_DIMENSION and 1 <= tex.height <= MAX_DIMENSION):
        raise Error("texture width and height must be 1 to 65536")
    if tex.blocks.shape != (tex.blocks_wide * tex.blocks_high, BLOCK_BYTES[tex.format]):
        raise Error("texture data size does not match its dimensions")
