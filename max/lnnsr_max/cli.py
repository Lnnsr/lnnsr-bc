# SPDX-License-Identifier: MIT
"""lnnsr-max command-line tool: train a model, estimate / encode / decode textures, and benchmark."""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import __version__
from . import codec
from .bc import BLOCK_BYTES, Texture, read_dds, write_dds
from .model import FIELDS_BC1, FIELDS_BC7

_MODEL = None


def _parse_off(text):
    off = np.zeros(10, np.bool_)
    for part in (text or "").split(","):
        if part.strip():
            j = int(part)
            if not 0 <= j < 10:
                raise SystemExit("lnnsr-max: --off takes context numbers 0-9")
            off[j] = True
    return off


def _model_from_args(a, fmt=None):
    if a.model:
        return codec.Model.load(a.model)
    if not a.cold:
        raise SystemExit("lnnsr-max: give a model (-m MODEL) or --cold")
    if fmt is None:
        raise SystemExit("lnnsr-max: --cold needs -f FORMAT")
    return codec.Model.cold(fmt, a.ecm_bits, _parse_off(a.off))


def _init(model_path, cold):
    global _MODEL
    _MODEL = codec.Model.load(model_path) if model_path else codec.Model.cold(*cold)
    _warm_up(_MODEL)


def _warm_up(model):
    """Compiles the numba kernels on a tiny texture, so that timings measure coding only."""
    bs = BLOCK_BYTES[model.format]
    blocks = np.zeros((4, bs), np.uint8)
    blocks[:, 0] = 0x40 if model.format == "bc7" else 0x1F   # BC7 mode 6
    tex = Texture(model.format, 8, 8, blocks)
    codec.decode(codec.encode(tex, model), model)
    codec.estimate(tex, model)


def _pool(a, model):
    cold = None if a.model else (model.format, model.ecm_bits, model.ecm[3])
    return ProcessPoolExecutor(max_workers=max(1, a.jobs), initializer=_init, initargs=(a.model, cold))


def _fields(fmt):
    return FIELDS_BC7 if fmt == "bc7" else FIELDS_BC1


def _out_path(src, out_dir, ext):
    p = Path(src).with_suffix(ext)
    return str(Path(out_dir) / p.name) if out_dir else str(p)


# ------------------------------------------------------------------------------------------------ workers

def _estimate_one(job):
    path, chunk_rows = job
    tex = read_dds(path)
    t0 = time.perf_counter()
    bits = codec.estimate(tex, _MODEL, chunk_rows)
    return path, tex.format, tex.width, tex.height, bits.tolist(), time.perf_counter() - t0


def _encode_one(job):
    path, chunk_rows, out_dir = job
    tex = read_dds(path)
    data = codec.encode(tex, _MODEL, chunk_rows)
    out = _out_path(path, out_dir, ".lnmx")
    Path(out).write_bytes(data)
    return out, tex.blocks.nbytes, len(data)


def _decode_one(job):
    path, out_dir = job
    tex = codec.decode(Path(path).read_bytes(), _MODEL)
    out = _out_path(path, out_dir, ".dds")
    write_dds(out, tex)
    return out


def _bench_one(job):
    path, chunk_rows = job
    tex = read_dds(path)
    stats = {}
    t0 = time.perf_counter()
    data = codec.encode(tex, _MODEL, chunk_rows, stats)
    t1 = time.perf_counter()
    back = codec.decode(data, _MODEL)
    t2 = time.perf_counter()
    exact = back.blocks.shape == tex.blocks.shape and bool(np.array_equal(back.blocks, tex.blocks))
    return dict(file=Path(path).name, format=tex.format, width=tex.width, height=tex.height,
                raw_bytes=tex.blocks.nbytes, bytes=len(data), ideal_bits=float(stats["ideal_bits"].sum()),
                dictionary="".join(str(c) for c in stats["dictionary"]), encode_s=round(t1 - t0, 4),
                decode_s=round(t2 - t1, 4), exact=int(exact))


# ------------------------------------------------------------------------------------------------ commands

def cmd_train(a):
    files = sorted(a.files, key=lambda p: os.path.basename(p))   # training depends on the order
    textures = []
    for f in files:
        tex = read_dds(f)
        if tex.format != a.format:
            print(f"skipping {f}: {tex.format}, not {a.format}", file=sys.stderr)
            continue
        textures.append(tex)
    t0 = time.perf_counter()
    model = codec.Model.train(a.format, textures, a.ecm_bits, _parse_off(a.off))
    model.save(a.output)
    print(f"trained a {a.format} model on {len(textures)} textures in {time.perf_counter() - t0:.1f} s: "
          f"{a.output} (id {model.id:016x})")


def cmd_estimate(a):
    model = _model_from_args(a, a.format)
    names = _fields(model.format)
    rows = []
    with _pool(a, model) as ex:
        for path, fmt, w, h, bits, secs in ex.map(_estimate_one, [(f, a.chunk_rows) for f in a.files]):
            rows.append([Path(path).name, fmt, w, h] + bits + [sum(bits), round(secs, 3)])
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["file", "format", "width", "height"] + [f"bits_{n}" for n in names] + ["bits", "seconds"])
            wr.writerows(rows)
    texels = sum(16 * ((r[2] + 3) // 4) * ((r[3] + 3) // 4) for r in rows)
    total = sum(r[-2] for r in rows)
    print(f"{len(rows)} {model.format} textures: {total / texels:.4f} bits per texel (ideal code length)")


def cmd_encode(a):
    model = _model_from_args(a, a.format)
    if a.output:
        os.makedirs(a.output, exist_ok=True)
    with _pool(a, model) as ex:
        for out, raw, size in ex.map(_encode_one, [(f, a.chunk_rows, a.output) for f in a.files]):
            print(f"{out}: {raw} -> {size} bytes ({8 * size / (raw / BLOCK_BYTES[model.format] * 16):.3f} bits per texel)")


def cmd_decode(a):
    model = _model_from_args(a, a.format)
    if a.output:
        os.makedirs(a.output, exist_ok=True)
    with _pool(a, model) as ex:
        for out in ex.map(_decode_one, [(f, a.output) for f in a.files]):
            print(out)


def cmd_bench(a):
    model = _model_from_args(a, a.format)
    rows = []
    with _pool(a, model) as ex:
        for r in ex.map(_bench_one, [(f, a.chunk_rows) for f in a.files]):
            rows.append(r)
            print(f"{r['file']}: {r['bytes']} bytes, {'exact' if r['exact'] else 'MISMATCH'}", flush=True)
    if a.csv and rows:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    texels = sum(16 * ((r["width"] + 3) // 4) * ((r["height"] + 3) // 4) for r in rows)
    raw = sum(r["raw_bytes"] for r in rows)
    size = sum(r["bytes"] for r in rows)
    ideal = sum(r["ideal_bits"] for r in rows)
    dec = sum(r["decode_s"] for r in rows)
    bad = sum(1 for r in rows if not r["exact"])
    print(f"{len(rows)} {model.format} textures: {8 * size / texels:.4f} bits per texel (files), "
          f"{ideal / texels:.4f} (ideal code length); decode {raw / dec / 1e6:.3f} MB/s per process; "
          + ("all files decode bit-exactly" if not bad else f"{bad} MISMATCHES"))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lnnsr-max", description="LNNSR-max: lossless recompression of BC1 / BC7 "
                                 "textures with a sequential context-mixing model.")
    ap.add_argument("--version", action="version", version=f"lnnsr-max {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, files="FILE.dds", model=True):
        if model:
            p.add_argument("-m", "--model", help="trained model (.npz)")
            p.add_argument("--cold", action="store_true", help="no trained model: start from empty statistics")
            p.add_argument("-f", "--format", choices=["bc1", "bc7"], help="format (with --cold)")
        p.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="parallel processes")
        p.add_argument("--ecm-bits", type=int, default=20, help="endpoint mixer: 2^N slots per context")
        p.add_argument("--off", default="", help="endpoint mixer contexts to switch off, e.g. 1,2,4")
        p.add_argument("files", nargs="+", metavar=files)

    p = sub.add_parser("train", help="train a model on textures of one format")
    p.add_argument("-f", "--format", choices=["bc1", "bc7"], required=True)
    p.add_argument("-o", "--output", required=True, help="model file (.npz)")
    common(p, model=False)
    p.set_defaults(fn=cmd_train)

    for name, fn, helptext in (("estimate", cmd_estimate, "ideal code length per field (the paper's estimates)"),
                               ("bench", cmd_bench, "encode, decode, check bit-exactness, report sizes and speed")):
        p = sub.add_parser(name, help=helptext)
        common(p)
        p.add_argument("--chunk-rows", type=int, default=0, help="independent chunks of N block rows (0: whole)")
        p.add_argument("--csv", help="per-texture results")
        p.set_defaults(fn=fn)

    p = sub.add_parser("encode", help="write FILE.lnmx for every input")
    common(p)
    p.add_argument("--chunk-rows", type=int, default=0, help="independent chunks of N block rows (0: whole)")
    p.add_argument("-o", "--output", help="output directory")
    p.set_defaults(fn=cmd_encode)

    p = sub.add_parser("decode", help="write FILE.dds for every input")
    common(p, files="FILE.lnmx")
    p.add_argument("-o", "--output", help="output directory")
    p.set_defaults(fn=cmd_decode)

    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except (codec.Error, OSError, ValueError) as e:
        print(f"lnnsr-max: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
