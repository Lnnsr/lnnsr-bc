"""Prepare the game-style texture sets for encoding (the paper's Section 4.1).

Usage: python prepare_game.py EXTRACT_DIR OUT_DIR
  EXTRACT_DIR: images unpacked from the downloaded archives by extract_game.sh, one directory per set
  OUT_DIR:     receives png/<set>__<name>.png, orig/<fmt>/<name>.dds (DDS files that already hold BC data, kept as
               shipped), manifest.csv and skipped.txt

Types: color, normal, mask (packed RGB masks, e.g. ORM), gray (single channel: R=G=B), ui (atlases).
Split: train/test by a hash of the material name, so all maps of one material fall into the same half.
Exact duplicates (same pixels) and textures smaller than 128 pixels or not a multiple of 4 are skipped. Compare the
result with manifest_game.csv next to this script, the manifest of the paper's runs.
Needs numpy and Pillow.
"""
import csv
import hashlib
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 8192 * 8192   # refuse anything larger (decompression-bomb guard)
EX = OUT = ORIG = DEST = None   # set in main() from the command line
MIN_DIM = 128

DXGI = {70: 'bc1', 71: 'bc1', 72: 'bc1', 73: 'bc2', 74: 'bc2', 75: 'bc2', 76: 'bc3', 77: 'bc3', 78: 'bc3',
        79: 'bc4', 80: 'bc4', 81: 'bc4s', 82: 'bc5', 83: 'bc5', 84: 'bc5s', 94: 'bc6h', 95: 'bc6h', 96: 'bc6h',
        97: 'bc7', 98: 'bc7', 99: 'bc7', 28: 'rgba8', 29: 'rgba8', 87: 'bgra8', 91: 'bgra8'}
FOURCC = {b'DXT1': 'bc1', b'DXT3': 'bc2', b'DXT5': 'bc3', b'ATI1': 'bc4', b'BC4U': 'bc4', b'ATI2': 'bc5',
          b'BC5U': 'bc5'}


def dds_info(p):
    with open(p, 'rb') as f:
        h = f.read(148)
    if len(h) < 128 or h[:4] != b'DDS ':
        return None
    hgt, wid = struct.unpack_from('<II', h, 12)
    mips = max(1, struct.unpack_from('<I', h, 28)[0])
    cc = h[84:88]
    if cc == b'DX10':
        fmt = DXGI.get(struct.unpack_from('<I', h, 128)[0], 'dxgi%d' % struct.unpack_from('<I', h, 128)[0])
    elif struct.unpack_from('<I', h, 80)[0] & 4:
        fmt = FOURCC.get(cc, 'cc_' + cc.decode('latin1', 'replace'))
    else:
        fmt = 'uncompressed'
    return dict(w=wid, h=hgt, mips=mips, fmt=fmt)


NORMAL = re.compile(r'(normal|_nrm|_nor(_|\b|gl|dx)|_n$|_n_|ddna|_norm)', re.I)
COLOR = re.compile(r'(basecolor|base_color|albedo|diffuse|_diff|_col(or)?$|_col_|_d$|_bc$|_alb|emissive|_emit|color)', re.I)
MASK = re.compile(r'(rough|metal|_ao|occlusion|spec|gloss|height|disp|bump|opacity|alpha|mask|_orm|_arm|_rma|_mra|'
                  r'_s$|_h$|_r$|_m$|cavity|_ssr|thick)', re.I)


def classify(stem, arr):
    """Name-based type, with pixel checks: identical channels -> gray; a normal-map test on the mean colour."""
    rgb = arr[..., :3].astype(np.int16)
    if np.all(rgb[..., 0] == rgb[..., 1]) and np.all(rgb[..., 1] == rgb[..., 2]):
        return 'gray'
    if NORMAL.search(stem):
        return 'normal'
    if COLOR.search(stem):
        return 'color'
    if MASK.search(stem):
        return 'mask'
    m = rgb.reshape(-1, 3).mean(0)
    if abs(m[0] - 128) < 20 and abs(m[1] - 128) < 20 and m[2] > 180:
        return 'normal'
    return 'color'


LONGKEY = re.compile(r'[_\-. ](basecolor|base_color|albedo|diffuse|norm|roughness|metalness|metallic|specular|'
                     r'emissive|opacity|height|displacement|occlusion)', re.I)


def material(stem):
    """Material name: the file stem cut at its first map keyword, then without short map suffixes."""
    m = LONGKEY.search(stem)
    if m and m.start() > 0:
        stem = stem[:m.start()]
    s = re.sub(r'([_\-. ](basecolor|base_color|albedo|diffuse|diff|color|col|normal|normalmap|nrm|nor_gl|nor_dx|nor|'
               r'n|roughness|rough|metallic|metalness|metal|ao|occlusion|specular|spec|gloss|height|displacement|disp|'
               r'bump|opacity|alpha|mask|orm|arm|rma|emissive|emit|d|s|h|r|m|bc|ddna)\d*)+$', '', stem, flags=re.I)
    return s.lower() or stem.lower()


def split_of(set_name, mat):
    return 'test' if hashlib.sha1(('%s/%s' % (set_name, mat)).encode()).digest()[0] & 1 else 'train'


def to_array(im):
    if im.mode in ('I;16', 'I;16B', 'I', 'F'):
        a = np.asarray(im, dtype=np.float64)
        a = np.clip(a / max(1.0, a.max()) * 255 + 0.5, 0, 255).astype(np.uint8)
        return np.stack([a, a, a], -1)
    im = im.convert('RGBA')
    a = np.asarray(im)
    return a if a[..., 3].min() < 255 else a[..., :3]


def save(arr, path):
    Image.fromarray(arr, 'RGBA' if arr.shape[2] == 4 else 'RGB').save(path, optimize=False, compress_level=3)


def kenney_atlases(set_dir, set_name, rows, seen):
    """Shelf-pack the hi-res ('double') sprites of a Kenney pack into 1024x1024 RGBA atlases."""
    sprites = sorted(p for p in set_dir.rglob('*.png') if 'double' in p.parts or 'Double' in str(p))
    if not sprites:
        sprites = sorted(set_dir.rglob('*.png'))
    ims = []
    for p in sprites:
        try:
            im = Image.open(p).convert('RGBA')
        except Exception as e:  # noqa: BLE001
            print('skip', p, e)
            continue
        if im.width <= 1020 and im.height <= 1020:
            ims.append(im)
    ims.sort(key=lambda im: (-im.height, -im.width))
    atlases, cur, x, y, sh = [], None, 2, 2, 0
    for im in ims:
        if cur is None:
            cur = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)); x, y, sh = 2, 2, 0
        if x + im.width + 2 > 1024:
            x, y, sh = 2, y + sh + 2, 0
        if y + im.height + 2 > 1024:
            atlases.append(cur)
            cur = Image.new('RGBA', (1024, 1024), (0, 0, 0, 0)); x, y, sh = 2, 2, 0
        cur.paste(im, (x, y))
        x += im.width + 2
        sh = max(sh, im.height)
    if cur is not None:
        atlases.append(cur)
    for i, a in enumerate(atlases):
        name = '%s__atlas%02d' % (set_name, i)
        arr = np.asarray(a)
        save(arr, OUT / (name + '.png'))
        rows.append(dict(name=name, set=set_name, type='ui', w=1024, h=1024, alpha=1, src='png', src_fmt='',
                         mips=1, split=split_of(set_name, 'atlas%02d' % i), source=str(set_dir.relative_to(EX).as_posix())))
    print('%s: %d sprites -> %d atlases' % (set_name, len(ims), len(atlases)))


def main():
    global EX, OUT, ORIG, DEST
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    EX, DEST = Path(sys.argv[1]), Path(sys.argv[2])
    OUT, ORIG = DEST / 'png', DEST / 'orig'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, seen, names = [], {}, set()
    skipped = {}
    for set_dir in sorted(p for p in EX.iterdir() if p.is_dir()):
        s = set_dir.name
        if s.startswith('kenney'):
            kenney_atlases(set_dir, s, rows, seen)
            continue
        files = sorted(p for p in set_dir.rglob('*') if p.suffix.lower() in ('.png', '.tga', '.jpg', '.jpeg', '.dds')
                       and not p.name.startswith('._') and not p.name.startswith('Render_'))
        for p in files:
            stem = p.stem
            info = dds_info(p) if p.suffix.lower() == '.dds' else None
            try:
                im = Image.open(p)
                im.load()
            except Exception as e:  # noqa: BLE001
                skipped[str(p.relative_to(EX))] = 'decode: %s' % e
                continue
            if min(im.size) < MIN_DIM or im.width % 4 or im.height % 4:
                skipped[str(p.relative_to(EX))] = 'size %dx%d' % im.size
                continue
            arr = to_array(im)
            dig = hashlib.sha1(arr.tobytes()).hexdigest()
            if dig in seen:
                skipped[str(p.relative_to(EX))] = 'duplicate of ' + seen[dig]
                continue
            name = '%s__%s' % (s, re.sub(r'[^A-Za-z0-9_.-]', '_', stem))
            while name in names:
                name += '_'
            names.add(name)
            seen[dig] = name
            typ = classify(stem, arr)
            save(arr, OUT / (name + '.png'))
            row = dict(name=name, set=s, type=typ, w=im.width, h=im.height, alpha=int(arr.shape[2] == 4),
                       src=p.suffix.lower()[1:], src_fmt=info['fmt'] if info else '', mips=info['mips'] if info else 1,
                       split=split_of(s, material(stem)), source=str(p.relative_to(EX).as_posix()))
            rows.append(row)
            if info and info['fmt'] in ('bc1', 'bc3', 'bc4', 'bc5', 'bc7'):
                d = ORIG / info['fmt']
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, d / (name + '.dds'))
        print('%s: %d images so far' % (s, len(rows)))
    with open(DEST / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(DEST / 'skipped.txt', 'w') as f:
        for k, v in sorted(skipped.items()):
            f.write('%s\t%s\n' % (k, v))
    # summary
    from collections import Counter
    c = Counter((r['set'], r['type']) for r in rows)
    for k in sorted(c):
        print('%-16s %-7s %4d' % (k[0], k[1], c[k]))
    print('orig BC formats:', Counter(r['src_fmt'] for r in rows if r['src_fmt']))
    print('splits:', Counter(r['split'] for r in rows))
    print('skipped:', len(skipped), Counter(v.split(' ')[0] for v in skipped.values()))


if __name__ == '__main__':
    sys.exit(main())
