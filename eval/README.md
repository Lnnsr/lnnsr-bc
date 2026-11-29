# Reproducing the paper's lossless results

This folder rebuilds the test sets of the paper and runs the lossless comparison with the released tools:
LNNSR-strong (the `bcmix` tool, with and without its zstd fallback) against `zstd -19` and `xz -9e` on every BC1, BC4,
BC5 and BC7 test set, and with `--max` LNNSR-max (the `lnnsr-max` Python package) on the BC1 and BC7 sets it was
evaluated on. Everything runs on one machine; a CUDA GPU makes the LNNSR-strong decode check much faster but is not
required.

| File | Purpose |
|---|---|
| `lists/<set>.train`, `lists/<set>.test` | the texture names of the train and test half of every set |
| `manifest_game.csv` | the game-style textures as the paper's runs saw them: set, map type, size, alpha, split, source file |
| `polyhaven_md5.txt` | MD5 of the 210 Poly Haven PNGs the paper used |
| `fetch_polyhaven.py` | downloads the scanned collection (70 Poly Haven materials, 3 maps each, 2K PNG) |
| `extract_game.sh` | unpacks the image files of the game-style archives |
| `prepare_game.py` | turns them into PNGs (UI sprites shelf-packed into 1024 x 1024 atlases), types and splits them |
| `encode.sh` | encodes every set with `bc7enc_rdo`, with the paper's settings |
| `run_eval.py` | trains a model per set, codes the test textures, checks the round trip, writes `summary.md` |

## Requirements

- the `bcmix` tool of this repository (`cmake -S strong -B build && cmake --build build`, see `strong/README.md`)
- for `--max`: the `lnnsr-max` package of this repository with numpy and numba (`pip install ./max`)
- `bc7enc_rdo` (https://github.com/richgel999/bc7enc_rdo), built with ISPC for the `-U` (bc7e) encoder; the paper
  used commit b9438627
- for the `xubc7_poly` set only (LNNSR-max): `basisu` of Basis Universal (https://github.com/BinomialLLC/basis_universal),
  commit 073eb6a0 in the paper
- Python 3.10+ with numpy and Pillow (only `prepare_game.py` needs them), `unzip`, and bash
- about 15 GB of disk space for the source images and the encoded files

## Steps

```sh
# 1. Scanned collection: 70 materials x 3 maps from Poly Haven (CC0)
python eval/fetch_polyhaven.py data/poly_png

# 2. Game-style collections: download the archives listed below by hand into data/game_raw/<set>/, then
bash eval/extract_game.sh data/game_raw data/game_extract
python eval/prepare_game.py data/game_extract data/game      # writes data/game/{png,orig,manifest.csv}

# 3. Encode every set (train and test halves); BASISU=path/to/basisu adds the xubc7_poly set
bash eval/encode.sh path/to/bc7enc data/poly_png data/game data/dds 8

# 4. Train, code and compare (all sets, or --sets bc7_poly bc1_game ...)
python eval/run_eval.py build/bcmix data/dds results

# 4b. The same with LNNSR-max too (CPU only, several hours: training is sequential and up to an hour per set);
#     --max-chunk-rows 2 also codes independent chunks of 2 block rows (16 KiB of BC7, 8 KiB of BC1)
python eval/run_eval.py build/bcmix data/dds results --max --max-chunk-rows 2
```

`prepare_game.py` should reproduce `manifest_game.csv`; if an archive has changed since, the names or splits may
differ and `encode.sh` will report missing files.

## Data sources

| Set | Source | License | Archive (SHA-256 of the copy used) |
|---|---|---|---|
| `poly` | [Poly Haven](https://polyhaven.com), via `fetch_polyhaven.py` | CC0 | 210 PNGs, MD5 in `polyhaven_md5.txt` |
| `bistro` | [Amazon Lumberyard Bistro](https://developer.nvidia.com/orca/amazon-lumberyard-bistro), NVIDIA ORCA | CC BY 4.0 | `Bistro_v5_2.zip` (0d50e3c7...3934e1) |
| `sponza` | [Intel Sponza 2022](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html), base scene | CC BY 4.0 | `main_sponza.zip` (b8bb8538...29b9) |
| `oga_hp1` | [8 handpainted style textures](https://opengameart.org/content/8-handpainted-style-textures), OpenGameArt | CC0 | `handpainted-style-textures.zip` (872fa67f...dc37) |
| `oga_hp2` | [8 handpainted style textures 2](https://opengameart.org/content/8-handpainted-style-textures-2), OpenGameArt | CC0 | `handpainted-style-textures-2.zip` (53d2974d...6a26) |
| `oga_hp3` | [2K handpainted style textures](https://opengameart.org/node/83684), OpenGameArt | CC0 | `handpainted-style-textures-3_0.zip` (c8ae3be9...e7ad) |
| `oga_rock` | [handpainted rock textures](https://opengameart.org/content/handpainted-rock-textures), OpenGameArt | CC0 | `hptex_pack_4_2k.zip` (cf9d10e1...e11a) |
| `itch_watercolor` | [Watercolor terrain textures](https://voxelcorelab.itch.io/watercolor-terrain-textures), Voxel Core Lab | CC0 | `VoxelCoreLab_Watercolor_Terrain_Textures_1024px.zip` (28d1aa7c...8519) |
| `kenney_ui` | [UI Pack](https://www.kenney.nl/assets/ui-pack), Kenney | CC0 | `ui-pack.zip` (a8a14a23...4318) |
| `kenney_scifi` | [UI Pack - Sci-Fi](https://www.kenney.nl/assets/ui-pack-sci-fi), Kenney | CC0 | `ui-pack-sci-fi.zip` (4ae5a494...668af) |

Full SHA-256 checksums are in `sources.sha256`. Check each page for the current license terms before redistributing
anything; the Bistro and Sponza textures require attribution (CC BY 4.0).

## Expected results

The paper's numbers for the full test sets (bits per texel over whole 4 x 4 blocks; raw BC1/BC4 = 4, BC5/BC7 = 8).
`run_eval.py` should give the same values for every set. For the two BC7 RDO sets this needs
`RDO_THREADS=paper eval/encode.sh ...`, which runs the RDO encoder with the paper's thread counts (32 for
bc7_rdo_poly, 24 for bc7_rdo_game) and reproduces the paper's files byte for byte. By default `encode.sh` runs it
single-threaded, and those two rows then differ slightly (sizes within about 0.03%).

| set | test textures | zstd -19 | xz -9e | LNNSR-strong | + zstd fallback | LNNSR-max (`--max`) |
|---|---:|---:|---:|---:|---:|---:|
| bc7_poly | 114 | 6.369 | 6.086 | 5.153 | 5.151 | 5.005 |
| bc7_rdo_poly | 114 | 5.108 | 4.776 | 4.608 | 4.553 | 4.454 |
| bc7enc_poly | 114 | 6.411 | 6.113 | 5.114 | 5.114 | 4.956 |
| xubc7_poly | 114 | 6.303 | 5.993 | 5.108 | 5.108 | 4.933 |
| bc7_game | 200 | 4.732 | 4.428 | 3.947 | 3.917 | 3.737 |
| bc7_rdo_game | 123 | 3.611 | 3.287 | 3.346 | 3.307 | 3.174 |
| bc1_poly | 114 | 2.783 | 2.529 | 2.297 | 2.292 | 2.234 |
| bc1_game | 111 | 2.120 | 1.891 | 1.780 | 1.775 | |
| bc1_orig | 56 | 1.461 | 1.279 | 1.238 | 1.221 | |
| bc4_game | 60 | 2.656 | 2.551 | 2.308 | 2.300 | |
| bc5_poly | 38 | 7.396 | 7.203 | 6.340 | 6.317 | |
| bc5_game | 77 | 5.670 | 5.397 | 4.754 | 4.717 | |
| bc5_orig | 52 | 4.123 | 3.825 | 3.462 | 3.382 | |

With `--max-chunk-rows 2`, LNNSR-max on independent chunks of 2 block rows gives bc7_poly 5.603, bc7_rdo_poly 5.021,
bc7enc_poly 5.469, xubc7_poly 5.444 and bc1_poly 2.469. The `_orig` sets are Bistro's own shipped DDS files (BC1 and
BC5), coded as shipped. The paper's other comparisons
(Brotli, GPU zstd and GDeflate, `bc_packed`, `bc_crunch`, paq8px, cmix and the commercial codecs) use third-party
tools with their own licenses and are not part of this kit.
