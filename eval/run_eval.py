"""Run the lossless evaluation of the paper with the released tool: for every test set, train a model on the set's
train textures, code the test textures with bcmix (which also reports zstd -19), and add xz -9e as a baseline.

Usage: python run_eval.py BCMIX DDS_DIR OUT_DIR [--sets SET ...] [--threads N] [--no-xz]
  BCMIX    the bcmix executable (build/bcmix)
  DDS_DIR  the output of encode.sh: DDS_DIR/<set>/<name>.dds
  OUT_DIR  receives <set>.bcmm (model), <set>.csv (per-texture sizes from bcmix bench) and summary.md

Sizes are in bits per texel over whole 4x4 blocks (raw BC1/BC4 = 4, BC5/BC7 = 8), summed over the test textures of a
set. "LNNSR-strong" is bcmix without its zstd fallback; "+ fallback" takes the smaller of bcmix and zstd -19 plus the
24-byte file header for each texture, as the encoder does. Decoding (bit-exact check) uses the GPU when bcmix was
built with CUDA, else the CPU decoder, which is much slower. Standard library only.
"""
import argparse
import csv
import lzma
import os
import subprocess
import sys
from pathlib import Path

LISTS = Path(__file__).with_name('lists')
SETS = ['bc7_poly', 'bc7_rdo_poly', 'bc7_game', 'bc7_rdo_game', 'bc1_poly', 'bc1_game', 'bc1_orig', 'bc4_game',
        'bc5_poly', 'bc5_game', 'bc5_orig']


def names(s, part):
    return [l.strip() for l in open(LISTS / f'{s}.{part}') if l.strip()]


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


def run(cmd, cwd):
    print('  $', ' '.join(cmd[:6]), '...' if len(cmd) > 6 else '', flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('bcmix')
    ap.add_argument('dds_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--sets', nargs='+', default=SETS)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 8)
    ap.add_argument('--no-xz', action='store_true', help='skip the xz -9e baseline')
    a = ap.parse_args()
    bcmix = str(Path(a.bcmix).resolve())
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in a.sets:
        d = Path(a.dds_dir) / s
        train, test = names(s, 'train'), names(s, 'test')
        missing = [n for n in train + test if not (d / f'{n}.dds').exists()]
        if missing:
            print(f'{s}: {len(missing)} files missing in {d} (e.g. {missing[0]}), skipped')
            continue
        print(f'== {s}: {len(train)} train, {len(test)} test', flush=True)
        fmt = s.split('_')[0]
        model = out / f'{s}.bcmm'
        # file names relative to the set directory keep the command line short
        run([bcmix, 'train', '-f', fmt, '-o', str(model), '-t', str(a.threads)] + [f'{n}.dds' for n in train], d)
        run([bcmix, 'bench', '-m', str(model), '-r', '1', '-t', str(a.threads), '--no-zstd', '--csv',
             str(out / f'{s}.csv')] + [f'{n}.dds' for n in test], d)
        r = list(csv.DictReader(open(out / f'{s}.csv')))
        texels = sum(16 * ((int(x['width']) + 3) // 4) * ((int(x['height']) + 3) // 4) for x in r)
        bpp = lambda total: 8 * total / texels
        zstd = bpp(sum(int(x['zstd19']) for x in r))
        ours = bpp(sum(int(x['bcmix']) for x in r))
        fb = bpp(sum(min(int(x['bcmix']), int(x['zstd19']) + 24) for x in r))
        xz = None
        if not a.no_xz:
            xz = bpp(sum(len(lzma.compress(payload(d / x['file']), preset=9 | lzma.PRESET_EXTREME,
                                           check=lzma.CHECK_CRC64)) for x in r))
        rows.append((s, len(r), zstd, xz, ours, fb))
        print(f'  zstd -19 {zstd:.3f}, xz -9e {"--" if xz is None else f"{xz:.3f}"}, LNNSR-strong {ours:.3f}, '
              f'+ fallback {fb:.3f} bpp', flush=True)
    pct = lambda x, y: f'{100 * (x - y) / y:+.1f}%' if y else '--'
    lines = ['| set | test textures | zstd -19 | xz -9e | LNNSR-strong | + zstd fallback | vs zstd | vs xz |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s, n, zstd, xz, ours, fb in rows:
        lines.append(f'| {s} | {n} | {zstd:.3f} | {"--" if xz is None else f"{xz:.3f}"} | {ours:.3f} | {fb:.3f} | '
                     f'{pct(fb, zstd)} | {"--" if xz is None else pct(fb, xz)} |')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    sys.exit(main())
