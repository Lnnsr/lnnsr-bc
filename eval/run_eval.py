"""Run the lossless evaluation of the paper with the released tools: for every test set, train a model on the set's
train textures, code the test textures with bcmix (which also reports zstd -19), and add xz -9e as a baseline. With
--max, also train and run LNNSR-max (the Python package in ../max) on the BC1 and BC7 sets it was evaluated on.

Usage: python run_eval.py BCMIX DDS_DIR OUT_DIR [--sets SET ...] [--threads N] [--no-xz] [--max] [--max-chunk-rows N]
  BCMIX    the bcmix executable (build/bcmix)
  DDS_DIR  the output of encode.sh: DDS_DIR/<set>/<name>.dds
  OUT_DIR  receives <set>.bcmm (model), <set>.csv (per-texture sizes from bcmix bench), with --max <set>.max.npz and
           <set>.max.csv (lnnsr-max bench), and summary.md

Sizes are in bits per texel over whole 4x4 blocks (raw BC1/BC4 = 4, BC5/BC7 = 8), summed over the test textures of a
set. "LNNSR-strong" is bcmix without its zstd fallback; "+ fallback" takes the smaller of bcmix and zstd -19 plus the
24-byte file header for each texture, as the encoder does. Decoding (bit-exact check) uses the GPU when bcmix was
built with CUDA, else the CPU decoder, which is much slower. LNNSR-max encodes and decodes every texture on the CPU
(about 0.65 MB/s per process) and checks the round trip; its training is sequential and takes up to an hour per set.
Standard library only (LNNSR-max needs numpy and numba).
"""
import argparse
import csv
import lzma
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LISTS = HERE / 'lists'
MAX_DIR = HERE.parent / 'max'
SETS = ['bc7_poly', 'bc7_rdo_poly', 'bc7_game', 'bc7_rdo_game', 'bc1_poly', 'bc1_game', 'bc1_orig', 'bc4_game',
        'bc5_poly', 'bc5_game', 'bc5_orig', 'bc7enc_poly', 'xubc7_poly']
MAX_SETS = {'bc7_poly', 'bc7_rdo_poly', 'bc7enc_poly', 'xubc7_poly', 'bc1_poly', 'bc7_game', 'bc7_rdo_game'}


def names(s, part):
    return [line.strip() for line in open(LISTS / f'{s}.{part}') if line.strip()]


def payload(path):
    """BC data of the top mip level of a DDS file (legacy or DX10 header)."""
    d = Path(path).read_bytes()
    u32 = lambda o: int.from_bytes(d[o:o + 4], 'little')
    h, w = u32(12), u32(16)
    header, block = 128, 16
    if d[84:88] == b'DX10':
        header = 148
        if u32(128) in (70, 71, 72, 79, 80, 81):
            block = 8
    elif d[84:88] in (b'DXT1', b'ATI1', b'BC4U'):
        block = 8
    return d[header:header + ((w + 3) // 4) * ((h + 3) // 4) * block]


def run(cmd, cwd, env=None):
    print('  $', ' '.join(str(c) for c in cmd[:7]), '...' if len(cmd) > 7 else '', flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env=env)


def texels_of(r):
    return 16 * ((int(r['width']) + 3) // 4) * ((int(r['height']) + 3) // 4)


def run_max(a, s, d, fmt, train, test, out):
    """LNNSR-max on one set: train, then encode + decode every test texture. Returns {column: bpp}."""
    env = dict(os.environ, PYTHONPATH=str(MAX_DIR) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    lm = [a.python, '-m', 'lnnsr_max']
    model = out / f'{s}.max.npz'
    if not model.exists():
        run(lm + ['train', '-f', fmt, '-o', str(model)] + [f'{n}.dds' for n in train], d, env)
    res = {}
    for rows_, tag in [(0, 'LNNSR-max')] + ([(a.max_chunk_rows, f'LNNSR-max, {a.max_chunk_rows}-row chunks')]
                                           if a.max_chunk_rows else []):
        name = out / (f'{s}.max.csv' if rows_ == 0 else f'{s}.max_chunk{rows_}.csv')
        run(lm + ['bench', '-m', str(model), '-j', str(a.threads), '--chunk-rows', str(rows_), '--csv', str(name)]
            + [f'{n}.dds' for n in test], d, env)
        r = list(csv.DictReader(open(name)))
        bad = [x['file'] for x in r if x['exact'] != '1']
        if bad:
            raise SystemExit(f'{s}: LNNSR-max round trip failed for {bad[:3]}')
        res[tag] = 8 * sum(int(x['bytes']) for x in r) / sum(texels_of(x) for x in r)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bcmix')
    ap.add_argument('dds_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--sets', nargs='+', default=SETS)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 8)
    ap.add_argument('--no-xz', action='store_true', help='skip the xz -9e baseline')
    ap.add_argument('--max', action='store_true', help='also run LNNSR-max (../max) on the sets it supports')
    ap.add_argument('--max-chunk-rows', type=int, default=0, help='also run LNNSR-max on chunks of N block rows')
    ap.add_argument('--python', default=sys.executable, help='Python interpreter for LNNSR-max')
    a = ap.parse_args()
    bcmix = str(Path(a.bcmix).resolve())
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    max_cols = []
    for s in a.sets:
        d = Path(a.dds_dir) / s
        train, test = names(s, 'train'), names(s, 'test')
        missing = [n for n in train + test if not (d / f'{n}.dds').exists()]
        if missing:
            print(f'{s}: {len(missing)} files missing in {d} (e.g. {missing[0]}), skipped')
            continue
        print(f'== {s}: {len(train)} train, {len(test)} test', flush=True)
        fmt = 'bc7' if s.startswith(('bc7enc', 'xubc7')) else s.split('_')[0]
        model = out / f'{s}.bcmm'
        # file names relative to the set directory keep the command line short
        run([bcmix, 'train', '-f', fmt, '-o', str(model), '-t', str(a.threads)] + [f'{n}.dds' for n in train], d)
        run([bcmix, 'bench', '-m', str(model), '-r', '1', '-t', str(a.threads), '--no-zstd', '--csv',
             str(out / f'{s}.csv')] + [f'{n}.dds' for n in test], d)
        r = list(csv.DictReader(open(out / f'{s}.csv')))
        texels = sum(texels_of(x) for x in r)
        bpp = lambda total: 8 * total / texels
        zstd = bpp(sum(int(x['zstd19']) for x in r))
        ours = bpp(sum(int(x['bcmix']) for x in r))
        fb = bpp(sum(min(int(x['bcmix']), int(x['zstd19']) + 24) for x in r))
        xz = None
        if not a.no_xz:
            xz = bpp(sum(len(lzma.compress(payload(d / x['file']), preset=9 | lzma.PRESET_EXTREME,
                                           check=lzma.CHECK_CRC64)) for x in r))
        mx = run_max(a, s, d, fmt, train, test, out) if a.max and s in MAX_SETS else {}
        for k in mx:
            if k not in max_cols:
                max_cols.append(k)
        rows.append((s, len(r), zstd, xz, ours, fb, mx))
        print(f'  zstd -19 {zstd:.3f}, xz -9e {"--" if xz is None else f"{xz:.3f}"}, LNNSR-strong {ours:.3f}, '
              f'+ fallback {fb:.3f} bpp' + ''.join(f', {k} {v:.3f}' for k, v in mx.items()), flush=True)
    pct = lambda x, y: f'{100 * (x - y) / y:+.1f}%' if y else '--'
    cell = lambda x: '--' if x is None else f'{x:.3f}'
    lines = ['| set | test textures | zstd -19 | xz -9e | LNNSR-strong | + zstd fallback | vs zstd | vs xz |'
             + ''.join(f' {k} |' for k in max_cols),
             '|---|---:|---:|---:|---:|---:|---:|---:|' + '---:|' * len(max_cols)]
    for s, n, zstd, xz, ours, fb, mx in rows:
        lines.append(f'| {s} | {n} | {zstd:.3f} | {cell(xz)} | {ours:.3f} | {fb:.3f} | {pct(fb, zstd)} | '
                     f'{"--" if xz is None else pct(fb, xz)} |' + ''.join(f' {cell(mx.get(k))} |' for k in max_cols))
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
