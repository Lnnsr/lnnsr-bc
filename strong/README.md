# LNNSR-strong (bcmix)

Lossless recompression of GPU block-compressed textures (BC1, BC4, BC5, BC7) with a decoder that runs on the GPU.

Games ship textures already block-compressed, then pack them with a general-purpose compressor such as zstd. bcmix
replaces that last step: it models the blocks' structure (headers, endpoints, indices) with a context-mixing model
trained per game, and decodes thousands of block rows in parallel on the GPU. Decoding is bit-exact: the output is
the original block data, byte for byte.

bcmix is the implementation of LNNSR-strong (Lossless Neighbour-Network Shared-Row Recompression), the GPU model of
the two LNNSR models described in the accompanying paper. Results, and how it compares with the sequential CPU
model LNNSR-max ([../max](../max/README.md)), are in the repository's [README](../README.md).

## Building

Requirements: a C++17 compiler, CMake 3.24 or newer, zstd, and for the GPU decoder the CUDA toolkit (tested with
12.8 on Blackwell GPUs). From the repository root:

```sh
cmake -S strong -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j
./build/bcmix_tests
```

`CMAKE_CUDA_ARCHITECTURES` defaults to the GPU of the build machine (`native`). Without a CUDA compiler, or with
`-DBCMIX_CUDA=OFF`, the library is built with the CPU decoder only.

On Windows, the CPU-only build works with MSYS2 (UCRT64 toolchain with CMake, Ninja and zstd):
`cmake -S strong -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBCMIX_CUDA=OFF`. Run the programs from the UCRT64
shell, or put its `bin` folder on `PATH`, so that they find the runtime DLLs.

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
* `scripts/gen_mixer_luts.py`, run in this folder, regenerates `src/mixer_luts.inc`, the fixed stretch / squash
  tables of the mixer.

## License

MIT, see [../LICENSE](../LICENSE).
