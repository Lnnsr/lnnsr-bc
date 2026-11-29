# LNNSR-max

Lossless recompression of BC1 and BC7 textures with a sequential context-mixing model: LNNSR-max, the sequential CPU
model described in the accompanying paper. It shows how far the approach goes when decoding
does not have to be parallel. Its GPU-decodable version, LNNSR-strong, is the C++ / CUDA library in the parent folder
(bcmix).

LNNSR-max is a complete codec: `encode` writes a file, `decode` returns the original blocks bit for bit. It is
written in Python with numba and decodes about 0.65 MB/s on one CPU core (647 kB/s on an AMD EPYC 9124; 3.5 MB/s
with 8 processes on 8 cores), so it is a research reference, not a format for shipping games.

## Results

Test halves of Poly Haven scans and of free game-style collections (the Bistro and Sponza 2022 scenes,
hand-painted and stylized packs, UI atlases); each model was trained on the other half of its set. Sizes are in bits
per texel (raw BC1 = 4, BC7 = 8), and every file was decoded and compared byte for byte. The files are at most 0.07%
larger than the model's ideal code length (whole textures; 0.05-0.18% for chunks, which carry a few bytes each).

| set | textures | zstd -19 | xz -9e | LNNSR-strong (with fallback) | LNNSR-max | LNNSR-max, 16 KiB chunks |
|---|---:|---:|---:|---:|---:|---:|
| BC7 (bc7e), Poly Haven | 114 | 6.369 | 6.086 | 5.151 | **5.005** | 5.603 |
| BC7 RDO (bc7enc_rdo), Poly Haven | 114 | 5.108 | 4.776 | 4.553 | **4.454** | 5.021 |
| BC7 (bc7enc), Poly Haven | 114 | 6.411 | 6.113 | 5.114 | **4.956** | 5.469 |
| BC7 (XUBC7), Poly Haven | 114 | 6.303 | 5.993 | 5.108 | **4.933** | 5.444 |
| BC1, Poly Haven | 114 | 2.783 | 2.529 | 2.292 | **2.234** | 2.469 (8 KiB) |
| BC7 (bc7e), game-style | 200 | 4.732 | 4.428 | 3.917 | **3.737** | |
| BC7 RDO (bc7enc_rdo), game-style | 123 | 3.611 | 3.287 | 3.307 | **3.174** | |

LNNSR-strong is the GPU-decodable model in [../strong](../strong/README.md). The test sets and how to rebuild them are
described in [../eval](../eval/README.md); `python eval/run_eval.py ... --max` reproduces this table.

## Installing

Python 3.10 or newer with numpy and numba:

```sh
pip install ./max          # from the bcmix repository; installs the lnnsr-max command
```

The first run compiles the model with numba (about a minute) and caches it.

## Command-line tool

```sh
# Train a model on a sample of one game's textures (one format per model). Training reads the files in sorted
# name order, and the model depends on that order.
lnnsr-max train -f bc7 -o game.npz textures/train/*.dds

# Encode and decode (one process per file; -j sets the number of processes).
lnnsr-max encode -m game.npz -o packed/ textures/*.dds      # writes packed/*.lnmx
lnnsr-max decode -m game.npz -o unpacked/ packed/*.lnmx     # writes unpacked/*.dds

# Encode, decode, check bit-exactness, and report sizes and speed; --chunk-rows N codes independent chunks of N
# block rows (random access).
lnnsr-max bench -m game.npz --csv results.csv textures/test/*.dds

# The ideal code length per field (the sum of -log2 p of every symbol), as the paper's per-field figures.
lnnsr-max estimate -m game.npz --csv bits.csv textures/test/*.dds
```

`--cold` instead of `-m MODEL` (with `-f FORMAT`) uses no trained statistics. DDS files with a DXT1 or DX10 header
(BC1 or BC7) are read; only the top mip level is coded.

## Library

```python
from lnnsr_max import Model, read_dds, write_dds, encode, decode

model = Model.train("bc7", [read_dds(p) for p in sorted(train_paths)])
model.save("game.npz")

data = encode(read_dds("wall.dds"), model)        # bytes; chunk_rows=N for independent chunks
texture = decode(data, Model.load("game.npz"))     # bit-exact
write_dds("wall_decoded.dds", texture)
```

## How it works

Blocks are coded one by one in raster order with a range coder; every probability depends only on what was coded
before it.

* **Mode, partition, rotation, p-bits** (BC7): adaptive frequency tables whose contexts are the left and top
  blocks' values.
* **Endpoints**: every value is coded bit by bit, most significant bit first. Each bit's probability is a logistic
  mix of ten hashed context models conditioned on exact values already decoded: the best of eight candidate
  predictions from the neighbouring blocks and the block's earlier values (chosen by their recent errors), the
  previous one and two values, the other channels of the endpoint, the other endpoint, the neighbours' values, an
  order-0 context, a hash of all earlier values of the subset, and the same value in the matching left / last and
  top blocks. Tables and mixer weights adapt after every bit.
* **Indices**: each texel's index is coded with a context built from the median-edge (MED) prediction of its decoded
  left, top and top-left pixels, projected onto the block's palette, plus the left texel's index.
* **Repeats**: two move-to-front dictionaries of recent blocks and index patterns. The encoder codes every texture
  (or chunk) once with both and once with only the index dictionary, and keeps the smaller file.

A trained model holds the statistics after a pass over the training textures, scaled down so that they keep
adapting; every texture or chunk starts from a copy.

## Notes

* **Determinism.** The model uses floating-point arithmetic (including `log` and `exp`), and the decoder must
  compute exactly what the encoder computed. Decode on the same kind of platform that encoded (same CPU
  architecture, operating system and library versions). The results here were produced on x86-64 Linux with
  numba 0.68 and numpy 2.5. LNNSR-strong (bcmix) uses integer arithmetic and has no such restriction.
* **Speed.** Decoding runs at about the same speed as one encoding pass; encoding runs two passes.
* **Memory.** About 1.2 GB per process for a 4096 x 4096 BC7 texture; a trained model takes about 50 MB in memory
  (9-29 MB on disk).
* The files carry no checksum.

## File format

The compressed file (`.lnmx`) and model (`.npz`) formats are specified in [docs/format.md](docs/format.md).

## Tests

```sh
python max/tests/test_lnnsr_max.py      # or: pytest max/tests
```

## License

MIT, see [../LICENSE](../LICENSE).
