# SPDX-License-Identifier: MIT
"""Tests for lnnsr_max. Synthetic textures stand in for real ones: smooth endpoint fields with noise, all BC7
modes, reserved-mode blocks, and repeated blocks and index patterns, so that every model path (both dictionaries,
copies, all modes) is exercised. Run with pytest or directly: python tests/test_lnnsr_max.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lnnsr_max import Error, Model, Texture, decode, encode, estimate, read_dds, write_dds  # noqa: E402
from lnnsr_max import codec as C  # noqa: E402
from lnnsr_max import model as M  # noqa: E402
from lnnsr_max.bc import MODES, anchors, parse_bc1, parse_bc7, serialize_bc1, serialize_bc7  # noqa: E402
from lnnsr_max.rangecoder import new_encoder  # noqa: E402


def _field(x, y, fx, fy, phase, rng, noise):
    v = 127.5 + 100 * np.sin(fx * x + phase) * np.cos(fy * y + phase * 0.5)
    return int(np.clip(int(v) + rng.integers(-noise, noise + 1), 0, 255))


def bc7_texture(width, height, seed):
    rng = np.random.default_rng(seed)
    bw, bh = (width + 3) // 4, (height + 3) // 4
    n = bw * bh
    F = C._empty_fields("bc7", n)
    for b in range(n):
        x, y = b % bw, b // bw
        r = rng.integers(100)
        if x > 0 and r < 15:   # repeat a block from up to 16 columns to the left
            d = 1 + int(rng.integers(min(x, 16)))
            for k in F:
                F[k][b] = F[k][b - d]
            continue
        if r == 15:   # reserved mode
            F["mode"][b] = 8
            F["raw"][b] = rng.integers(0, 256, 16)
            F["raw"][b, 0] = 0
            continue
        m = int(((x // 8 + y // 8) * 3 + rng.integers(2)) % 8)
        ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2 = MODES[m]
        F["mode"][b] = m
        F["part"][b] = (x // 4 + rng.integers(2)) % (1 << pb) if pb else 0
        F["rot"][b] = rng.integers(1 << (rb + isb)) if rb else 0
        for c in range(4):
            bits = cb if c < 3 else ab
            for e in range(2 * ns if bits else 0):
                F["E"][b, c, e] = _field(4 * x + e, 4 * y + e, 0.11 + 0.03 * c, 0.07, 0.4 * c, rng, 6) >> (8 - bits)
        for k in range(2 * ns if epb else (ns if spb else 0)):
            F["P"][b, k] = rng.integers(2)
        anc = anchors(m, int(F["part"][b]))
        pattern = int(rng.integers(3))
        for t in range(16):
            v = t if pattern == 0 else ((t & 3) * 5 if pattern == 1 else int(rng.integers(16)))
            F["I1"][b, t] = v & ((1 << (ib - (t in anc))) - 1)
            if ib2:
                F["I2"][b, t] = (t // 3) & ((1 << (ib2 - (t == 0))) - 1)
        if x > 0 and rng.integers(10) == 0 and F["mode"][b - 1] == m and F["part"][b - 1] == F["part"][b]:
            F["I1"][b] = F["I1"][b - 1]
            F["I2"][b] = F["I2"][b - 1]
    return Texture("bc7", width, height, serialize_bc7(F), srgb=bool(seed % 2))


def bc1_texture(width, height, seed):
    rng = np.random.default_rng(seed)
    bw, bh = (width + 3) // 4, (height + 3) // 4
    n = bw * bh
    F = C._empty_fields("bc1", n)
    for b in range(n):
        x, y = b % bw, b // bw
        if x > 0 and rng.integers(100) < 15:
            d = 1 + int(rng.integers(min(x, 16)))
            F["E"][b], F["I"][b] = F["E"][b - d], F["I"][b - d]
            continue
        for c, bits in enumerate((5, 6, 5)):
            for e in range(2):
                F["E"][b, c, e] = _field(4 * x + 3 * e, 4 * y, 0.08 + 0.02 * c, 0.05, 0.7 * c, rng, 5) >> (8 - bits)
        if rng.integers(4) == 0:   # the other palette type
            F["E"][b] = F["E"][b][:, ::-1].copy()
        pattern = int(rng.integers(3))
        for t in range(16):
            F["I"][b, t] = (t // 2 if pattern == 0 else ((t & 3) if pattern == 1 else int(rng.integers(4)))) % 4
    return Texture("bc1", width, height, serialize_bc1(F))


def make(fmt, width, height, seed):
    return bc7_texture(width, height, seed) if fmt == "bc7" else bc1_texture(width, height, seed)


# ------------------------------------------------------------------------------------------------ tests

def test_block_formats():
    rng = np.random.default_rng(4)
    blocks = rng.integers(0, 256, (20000, 16), dtype=np.uint8)   # any 128 bits are a valid BC7 block
    blocks[::4, 0] = 0
    assert np.array_equal(serialize_bc7(parse_bc7(blocks)), blocks)
    blocks = rng.integers(0, 256, (5000, 8), dtype=np.uint8)
    assert np.array_equal(serialize_bc1(parse_bc1(blocks)), blocks)


def test_dds():
    for fmt in ("bc1", "bc7"):
        tex = make(fmt, 9, 6, 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.dds")
            write_dds(path, tex)
            back = read_dds(path)
        assert (back.format, back.width, back.height, back.srgb) == (tex.format, tex.width, tex.height, tex.srgb)
        assert np.array_equal(back.blocks, tex.blocks)


def test_encoder_matches_estimator():
    """The encoder and decoder compute exactly the probabilities of the cost-only pass."""
    for fmt in ("bc1", "bc7"):
        model = Model.train(fmt, [make(fmt, 64, 48, 100)], ecm_bits=14)
        tex = make(fmt, 72, 40, 7)
        F = C._parse(tex)
        for use_dict in (1, 2):
            rc, buf = new_encoder(1)
            cost = C._run(fmt, F, tex.blocks_wide, *model.fresh(), True, use_dict, M.OP_COST, rc, buf)
            data, enc = C._encode_chunk(fmt, F, tex.blocks_wide, model, use_dict, tex.blocks.nbytes)
            assert np.array_equal(cost, enc), (fmt, use_dict)
            # quantized probabilities make a file slightly larger or smaller than the ideal code length
            assert abs(8 * len(data) - cost.sum()) <= 0.01 * cost.sum() + 64, (fmt, use_dict, len(data), cost.sum())


def test_buffer_reuse():
    """Chunks coded with one reused set of working arrays give exactly what fresh copies give."""
    for fmt in ("bc1", "bc7"):
        model = Model.train(fmt, [make(fmt, 64, 48, 400)], ecm_bits=13)
        tex = make(fmt, 96, 40, 401)
        F = C._parse(tex)
        rc, buf = new_encoder(1)
        expected = np.zeros(len(M.FIELDS_BC7 if fmt == "bc7" else M.FIELDS_BC1))
        for s, e in C._chunks(len(tex.blocks), tex.blocks_wide, 2):
            costs = [C._run(fmt, C._slice(F, s, e), tex.blocks_wide, *model.fresh(), True, d, M.OP_COST, rc, buf)
                     for d in (1, 2)]
            best = (costs[0] if costs[0].sum() < costs[1].sum() else costs[1]).copy()
            best[C._dict_field(fmt)] += 1.0
            expected += best
        assert np.array_equal(estimate(tex, model, 2), expected), fmt


def test_round_trips():
    for fmt in ("bc1", "bc7"):
        training = [make(fmt, 128, 64, 200 + s) for s in range(2)]
        model = Model.train(fmt, training, ecm_bits=14)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.npz")
            model.save(path)
            loaded = Model.load(path)
        assert loaded.id == model.id
        cold = Model.cold(fmt, ecm_bits=12, off=[False, True] * 5)
        for (w, h), chunk_rows in [((1, 1), 0), ((5, 9), 0), ((64, 64), 0), ((130, 70), 0), ((130, 70), 2),
                                   ((64, 64), 3)]:
            tex = make(fmt, w, h, w * 7 + h)
            for m in (loaded, cold):
                data = encode(tex, m, chunk_rows)
                back = decode(data, m)
                assert np.array_equal(back.blocks, tex.blocks), (fmt, w, h, chunk_rows, m.trained)
                assert (back.width, back.height, back.srgb) == (w, h, tex.srgb)
            est = estimate(tex, loaded, chunk_rows).sum()
            assert est > 0
        try:
            decode(encode(make(fmt, 16, 16, 1), model), cold)
            raise AssertionError("decoded with the wrong model")
        except Error:
            pass


def test_corrupt_files():
    for fmt in ("bc1", "bc7"):
        model = Model.train(fmt, [make(fmt, 64, 64, 300)], ecm_bits=12)
        data = encode(make(fmt, 64, 64, 301), model, chunk_rows=4)
        for cut in range(0, len(data), 1 + len(data) // 40):
            try:
                decode(data[:cut], model)
                raise AssertionError("truncated file decoded")
            except Error:
                pass
        rng = np.random.default_rng(5)
        for _ in range(100):
            bad = bytearray(data)
            bad[C.HEADER.size + int(rng.integers(len(data) - C.HEADER.size))] ^= int(rng.integers(1, 256))
            try:
                decode(bytes(bad), model)
            except Error:
                pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name, flush=True)
            fn()
    print("all tests passed")
