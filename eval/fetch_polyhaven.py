"""Download the scanned collection of the paper: 70 CC0 materials from Poly Haven, three maps each at 2K PNG
(Diffuse = color, nor_gl = normal map, arm = ambient occlusion / roughness / metalness).

Usage: python fetch_polyhaven.py OUT_DIR

The material names come from polyhaven_md5.txt, next to this script, which also holds the MD5 of every file the
paper used. Every download is checked against the MD5 that the Poly Haven API reports; a file that differs from the
paper's MD5 (Poly Haven updated it since) is kept and reported, because sizes may then differ slightly.
Standard library only.
"""
import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = 'https://api.polyhaven.com'
UA = {'User-Agent': 'bcmix-eval/1.0'}
RES = '2k'


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def download(url, md5, dest):
    if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == md5:
        return 'cached'
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        data = r.read()
    if hashlib.md5(data).hexdigest() != md5:
        raise RuntimeError(f'MD5 mismatch for {url}')
    tmp = dest.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(dest)
    return 'ok'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    paper = {}
    for line in open(Path(__file__).with_name('polyhaven_md5.txt')):
        md5, name = line.split()
        paper[name] = md5
    materials = sorted({n.split('__')[0] for n in paper})
    jobs = []
    for mat in materials:
        files = get_json(f'{API}/files/{mat}')
        for m in ('Diffuse', 'nor_gl', 'arm'):
            e = files[m][RES]['png']
            jobs.append((e['url'], e['md5'], out / f'{mat}__{m}.png'))
    print(f'{len(materials)} materials, {len(jobs)} files')
    changed = []
    with ThreadPoolExecutor(8) as ex:
        for (url, md5, dest), status in zip(jobs, ex.map(lambda j: download(*j), jobs)):
            if paper.get(dest.name) != md5:
                changed.append(dest.name)
            print(status, dest.name, flush=True)
    if changed:
        print(f'{len(changed)} files differ from the versions used in the paper:', ', '.join(changed))


if __name__ == '__main__':
    main()
