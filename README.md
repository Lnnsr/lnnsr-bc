# LNNSR

Lossless recompression of GPU block-compressed textures (BC1, BC4, BC5, BC7).

Games ship textures already block-compressed, then pack them with a general-purpose compressor such as zstd. LNNSR
(Lossless Neighbour-Network Shared-Row Recompression) replaces that last step: it models the blocks' structure
(headers, endpoints, indices) with a context-mixing model, predicts each texel's index from decoded neighbor pixels,
and returns the identical block data, byte for byte. This repository holds the two LNNSR models described in
the accompanying paper.

| | [LNNSR-strong](strong/README.md) | [LNNSR-max](max/README.md) |
|---|---|---|
| folder | `strong/`: the bcmix library (C++17, CUDA) | `max/`: a Python package (numba) |
| formats | BC1, BC4, BC5, BC7 | BC1, BC7 |
| decoder | GPU, 0.28-0.74 GB/s of BC data on an RTX PRO 4500; CPU reference decoder | CPU, about 0.65 MB/s per core |
| model | 4 endpoint contexts, trained static tables plus adaptive tables per band of 32 block rows | 10 endpoint contexts, everything adaptive, one sequential pass |
| meant for | delivery and installation of games | reference: how far the approach goes without parallel decoding |

## Results

Test halves of free game-style texture collections (the Bistro and Sponza 2022 scenes, hand-painted and stylized
packs, UI atlases) and of Poly Haven scans; each model was trained on the other half of its set. Sizes are in bits
per texel (raw BC1 / BC4 = 4, BC5 / BC7 = 8). Every file was checked to decode bit-exactly.

### LNNSR-strong

Decode speed is GPU kernel time for the whole set in one call on an NVIDIA RTX PRO 4500 (Blackwell), with the data
already in GPU memory.

| set | textures | zstd -19 | LNNSR-strong | with zstd fallback | GPU decode |
|---|---:|---:|---:|---:|---:|
| BC7 (bc7e), game-style | 200 | 4.732 | 3.947 (-16.6%) | 3.917 (-17.2%) | 0.34 GB/s |
| BC7 RDO (bc7enc_rdo), game-style | 123 | 3.611 | 3.346 (-7.3%) | 3.307 (-8.4%) | 0.40 GB/s |
| BC1, game-style | 111 | 2.120 | 1.780 (-16.0%) | 1.775 (-16.3%) | 0.47 GB/s |
| BC4, game-style | 60 | 2.656 | 2.308 (-13.1%) | 2.300 (-13.4%) | 0.50 GB/s |
| BC5, game-style | 77 | 5.670 | 4.754 (-16.2%) | 4.717 (-16.8%) | 0.41 GB/s |
| BC5, Poly Haven normal maps | 38 | 7.396 | 6.340 (-14.3%) | 6.317 (-14.6%) | 0.38 GB/s |

LNNSR-strong trades decoding speed for size. zstd decodes about 1.1 GB/s on one CPU core and is the better choice
where decode time matters most; LNNSR-strong is meant for install and download time. Including host-side parsing
and the copies between host and GPU, it consumes compressed data at 1.1 Gbit/s or more, faster than most connections
deliver it, so decoding can run while a game downloads. It is not
designed for run-time loading. Training took 11-127 s and encoding 13-153 s per set on 8 CPU cores. Encoding a
2048x2048 BC7 texture takes about 2 s on one core, against about 41 s for producing the BC7 itself with bc7e and
about 89 s with bc7e plus RDO.

### LNNSR-max

LNNSR-max is smaller than LNNSR-strong on every set it covers, and decodes about 430 to 1,100 times more slowly:
647 kB/s on one core of an AMD EPYC 9124, 3.5 MB/s with 8 processes on 8 cores (encoding 232 kB/s on one core of
an AMD EPYC 7542; the encoder codes every texture twice and keeps the smaller file).
Its files are at most 0.07% larger than the model's ideal code length. The chunked column codes every texture as
independent chunks of 2 block rows, each starting from the trained statistics (random access).

| set | textures | zstd -19 | xz -9e | LNNSR-strong (with fallback) | LNNSR-max | LNNSR-max, 16 KiB chunks |
|---|---:|---:|---:|---:|---:|---:|
| BC7 (bc7e), Poly Haven | 114 | 6.369 | 6.086 | 5.151 | **5.005** | 5.603 |
| BC7 RDO (bc7enc_rdo), Poly Haven | 114 | 5.108 | 4.776 | 4.553 | **4.454** | 5.021 |
| BC7 (bc7enc), Poly Haven | 114 | 6.411 | 6.113 | 5.114 | **4.956** | 5.469 |
| BC7 (XUBC7), Poly Haven | 114 | 6.303 | 5.993 | 5.108 | **4.933** | 5.444 |
| BC1, Poly Haven | 114 | 2.783 | 2.529 | 2.292 | **2.234** | 2.469 (8 KiB) |
| BC7 (bc7e), game-style | 200 | 4.732 | 4.428 | 3.917 | **3.737** | |
| BC7 RDO (bc7enc_rdo), game-style | 123 | 3.611 | 3.287 | 3.307 | **3.174** | |

### Size and quality with RDO encoders

LNNSR replaces only the lossless stage and returns the identical BC file, so it helps most where the BC bits are
fixed: textures encoded without rate-distortion optimization (RDO), such as normal maps, and archives that receive
encoded files they may not re-encode. RDO BC encoders lower image quality so that LZ compressors such as zstd and xz
find more repeats, and data shaped that way favors LZ back ends. The table sweeps the RDO strength of bc7enc_rdo
(bc7e, `-zL -zc256`; L = 0 means no RDO) on the 114 Poly Haven test textures; PSNR is measured against the source
images over the RGB channels. LNNSR-strong includes its zstd fallback.

| RDO lambda | PSNR (dB) | zstd -19 | xz -9e | LNNSR-strong |
|---:|---:|---:|---:|---:|
| 0 (no RDO) | 41.0 | 6.369 | 6.086 | **5.151** |
| 0.5 | 38.8 | 5.680 | 5.349 | **4.859** |
| 1 | 35.6 | 5.107 | 4.775 | **4.553** |
| 2 | 31.8 | 4.369 | 4.050 | **4.035** |
| 4 | 29.1 | 3.736 | **3.437** | 3.509 |
| 8 | 27.2 | 2.556 | **2.312** | 2.519 |

With bc7enc_rdo, LNNSR-strong stays smaller than RDO plus zstd at every strength. Under strong RDO, below about
31 dB on Poly Haven and 40 dB on the game-style color, mask and UI textures, xz produces smaller files. At the size
that bc7enc_rdo plus xz reaches, LNNSR-strong on the non-RDO textures keeps 3.3 dB more PSNR (4.2 dB on the
game-style textures). These figures hold for bc7enc_rdo only: a stronger RDO encoder moves the whole size-quality
curve, and under strong RDO the choice of encoder matters more than the lossless stage. One model serves every RDO
strength: the model trained at lambda 1 costs at most 0.1% at the others.

## Getting started

LNNSR-strong (see [strong/README.md](strong/README.md)):

```sh
cmake -S strong -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ./build/bcmix_tests
./build/bcmix train -f bc7 -o game.bcmm textures/train/*.dds
./build/bcmix bench -m game.bcmm textures/test/*.dds
```

LNNSR-max (see [max/README.md](max/README.md)):

```sh
pip install ./max
lnnsr-max train -f bc7 -o game.npz textures/train/*.dds
lnnsr-max bench -m game.npz textures/test/*.dds
```

## Reproducing the results

[eval/](eval/README.md) rebuilds every test set from its public sources (texture lists, download and preparation
scripts, the encoder settings) and runs the comparison of both models with `zstd -19` and `xz -9e`, on one machine.

## Citing

See [CITATION.cff](CITATION.cff). The reference of the accompanying paper will be added when it is published.

## License

MIT, see [LICENSE](LICENSE). The texture collections used by [eval/](eval/README.md) are not part of this repository
and keep their own licenses (CC0 or CC BY 4.0).
