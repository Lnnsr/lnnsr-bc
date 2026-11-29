# bcmix

Lossless recompression of GPU block-compressed textures (BC1, BC4, BC5, BC7) with a decoder that runs on the GPU.

Games ship textures already block-compressed, then pack them with a general-purpose compressor such as zstd. bcmix
replaces that last step: it models the blocks' structure (headers, endpoints, indices) with a context-mixing model
trained per game, and decodes thousands of block rows in parallel on the GPU. Decoding is bit-exact: the output is
the original block data, byte for byte.

bcmix is the implementation of LNNSR-strong (Lossless Neighbor-Network Shared-Row Recompression), the GPU model of
the LNNSR-BC family described in the accompanying paper.

## Results

Test halves of free game-style texture collections (the Bistro and Sponza 2022 scenes, hand-painted and stylized
packs, UI atlases) and of Poly Haven scans; each model was trained on the other half of its set. Sizes are in bits
per texel (raw BC1 / BC4 = 4, BC5 / BC7 = 8). Decode speed is for the whole set in one call on an NVIDIA RTX PRO
4500 (Blackwell), and every file was checked to decode bit-exactly.

| set | textures | zstd -19 | bcmix | bcmix with zstd fallback | GPU decode |
|---|---:|---:|---:|---:|---:|
| BC7 (bc7e), game-style | 200 | 4.732 | 3.947 (-16.6%) | 3.917 (-17.2%) | 0.34 GB/s |
| BC7 RDO (bc7enc_rdo), game-style | 123 | 3.611 | 3.346 (-7.3%) | 3.307 (-8.4%) | 0.40 GB/s |
| BC1, game-style | 111 | 2.120 | 1.780 (-16.1%) | 1.775 (-16.3%) | 0.47 GB/s |
| BC4, game-style | 60 | 2.656 | 2.308 (-13.1%) | 2.300 (-13.4%) | 0.50 GB/s |
| BC5, game-style | 77 | 5.670 | 4.754 (-16.2%) | 4.718 (-16.8%) | 0.41 GB/s |
| BC5, Poly Haven normal maps | 38 | 7.396 | 6.340 (-14.3%) | 6.317 (-14.6%) | 0.38 GB/s |

bcmix trades decoding speed for size. zstd decodes about 1.1 GB/s on one CPU core and is the better choice where
decode time matters most; bcmix is meant for install and download time. It consumes compressed data at 1.3 Gbit/s
or more, faster than most connections deliver it, so decoding can run while a game downloads. It is not designed
for run-time loading. Training took 11-127 s and encoding 13-153 s per set on 8 CPU cores. Encoding a 2048x2048
BC7 texture takes about 2 s on one core, against about 41 s for producing the BC7 itself with bc7e and about 89 s
with bc7e plus RDO.

### Size and quality with RDO encoders

bcmix replaces only the lossless stage and returns the identical BC file, so it helps most where the BC bits are
fixed: textures encoded without rate-distortion optimization (RDO), such as normal maps, and archives that receive
encoded files they may not re-encode. RDO BC encoders lower image quality so that LZ compressors such as zstd and xz
find more repeats, and data shaped that way favors LZ back ends. The table sweeps the RDO strength of bc7enc_rdo
(bc7e, `-zL -zc256`; L = 0 means no RDO) on the 114 Poly Haven test textures; PSNR is measured against the source
images over the RGB channels. bcmix includes its zstd fallback.

| RDO lambda | PSNR (dB) | zstd -19 | xz -9e | bcmix |
|---:|---:|---:|---:|---:|
| 0 (no RDO) | 41.0 | 6.369 | 6.086 | **5.151** |
| 0.5 | 38.8 | 5.680 | 5.349 | **4.859** |
| 1 | 35.6 | 5.107 | 4.775 | **4.553** |
| 2 | 31.8 | 4.369 | 4.050 | **4.035** |
| 4 | 29.1 | 3.736 | **3.437** | 3.509 |
| 8 | 27.2 | 2.556 | **2.312** | 2.519 |

With bc7enc_rdo, bcmix stays smaller than RDO plus zstd at every strength. Under strong RDO, below about 31 dB on
Poly Haven and 40 dB on the game-style color, mask and UI textures, xz produces smaller files. At the size that
bc7enc_rdo plus xz reaches, bcmix on the non-RDO textures keeps 3.3 dB more PSNR (4.2 dB on the game-style
textures). These figures hold for bc7enc_rdo only: a stronger RDO encoder moves the whole size-quality curve, and
under strong RDO the choice of encoder matters more than the lossless stage. One model serves every RDO strength:
the model trained at lambda 1 costs at most 0.1% at the others.

### Reproducing the results

[eval/](eval/README.md) rebuilds every test set from its public sources (texture lists, download and preparation
scripts, the encoder settings) and runs the comparison with `zstd -19` and `xz -9e`, on one machine.

## Building

Requirements: a C++17 compiler, CMake 3.24 or newer, zstd, and for the GPU decoder the CUDA toolkit (tested with
12.8 on Blackwell GPUs).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
./build/bcmix_tests
```

`CMAKE_CUDA_ARCHITECTURES` defaults to the GPU of the build machine (`native`). Without a CUDA compiler, or with
`-DBCMIX_CUDA=OFF`, the library is built with the CPU decoder only.

## Command-line tool

```sh
# Train a model on a sample of one game's textures (one format per model).
bcmix train -f bc7 -o game.bcmm textures/train/*.dds

# Encode and decode.
bcmix encode -m game.bcmm -o packed/ textures/*.dds        # writes packed/*.bcmx
bcmix decode -m game.bcmm -o unpacked/ packed/*.bcmx       # writes unpacked/*.dds (GPU if available)

# Compare with zstd -19 and check that everything decodes bit-exactly.
bcmix bench -m game.bcmm --csv sizes.csv textures/test/*.dds
```

DDS files with legacy (DXT1, ATI1, ATI2) or DX10 headers are read; only the top mip level is coded.

## Library

```cpp
#include <bcmix/bcmix.hpp>

bcmix::Model model = bcmix::Model::train(bcmix::Format::BC7, training_textures);
model.save("game.bcmm");

std::vector<uint8_t> file = bcmix::encode(texture, model);      // CPU, multithreaded
bcmix::Texture same = bcmix::decode(file, model);               // CPU reference decoder

bcmix::GpuDecoder gpu(model);                                    // decodes many files per call
std::vector<bcmix::Texture> textures = gpu.decode(files);
```

A `bcmix::Texture` is one mip level: format, dimensions and the raw blocks. Errors (unreadable or corrupt input,
a file coded with another model, CUDA failures) throw `bcmix::Error`; running out of memory throws
`std::bad_alloc`. A corrupt file never makes a decoder read or write outside its buffers. A `GpuDecoder` must not be
used from several threads at once.

## How it works

Each texture is coded in two passes.

* **Pass 1: block headers and endpoints.** A block is either a copy of one of the 16 blocks to its left, or its
  header (BC7: mode, partition, rotation, p-bits) is coded with frequency tables, optionally followed by a symbol that
  copies the indices of a nearby block. Endpoint values are coded bit by bit, each bit's probability a logistic mix
  of four hashed context models: the best of eight candidate predictions from the neighbors (ranked during
  training), the other channels, the earlier values of the block, and the same value in a matching block. Every
  context reads a static table trained on the game's textures and a small adaptive table.
* **Pass 2: indices.** Each texel's index is coded with a context built from the median-edge prediction of its
  decoded left, top and top-left pixels, projected onto the block's palette.

For the GPU, pass 1 splits the texture into bands of 32 block rows and segments of 512 columns, each with its own
adaptive state. A warp decodes one band segment: lane j decodes block row j along a wavefront, so every block's
neighbors are decoded before it, and all lanes decode their endpoint bits in lockstep: they read the shared model
state, synchronize, then add their updates with integer atomics, whose order does not matter. Pass 2 decodes bands
of 16 texel rows the same way. The CPU encoder runs the same model code in the same order, and all arithmetic is
integer (plus one correctly rounded division), so GPU and CPU agree bit for bit.

Every texture also gets the better of its own frequency tables and the trained ones, and the encoder stores a plain
zstd stream instead whenever that is smaller.

The formats are specified in [docs/format.md](docs/format.md).

## Notes

* Decoding needs about 210 bytes of memory per block (BC7; about 100 for BC1-BC5) plus 1 MiB of adaptive model
  state per band segment of 32 x 512 blocks: about 300 MB for a 4096 x 4096 BC7 texture. `GpuDecoder` splits large
  requests into batches that fit in half of the free GPU memory.
* A model is specific to one format and is meant for textures like those it was trained on; files record the
  model's id and refuse to decode with another one. Training on a few dozen textures of a game is typical.
* The files carry no checksum; integrity checking is left to the archive that holds them.
* `scripts/gen_mixer_luts.py` regenerates `src/mixer_luts.inc`, the fixed stretch / squash tables of the mixer.

## Citing

See [CITATION.cff](CITATION.cff). The reference of the accompanying paper will be added when it is published.

## License

MIT, see [LICENSE](LICENSE). The texture collections used by [eval/](eval/README.md) are not part of this repository
and keep their own licenses (CC0 or CC BY 4.0).
