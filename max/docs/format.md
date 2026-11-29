# LNNSR-max file formats

All integers are little-endian.

## Compressed texture (`.lnmx`)

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `LNMX` |
| 4 | 1 | version, 1 |
| 5 | 1 | format: 1 = BC1, 7 = BC7 |
| 6 | 1 | flags: bit 0 = sRGB; other bits 0 |
| 7 | 1 | 0 |
| 8 | 4 | width in texels, 1 to 65536 |
| 12 | 4 | height in texels, 1 to 65536 |
| 16 | 8 | id of the model the file was coded with |
| 24 | 4 | rows of blocks per chunk (0 = the whole texture is one chunk) |
| 28 | 4 | 0 |
| 32 | | the size of every chunk (unsigned LEB128), then the chunks |

The texture is one mip level of `ceil(width / 4) x ceil(height / 4)` blocks in raster order, 8 bytes per block
(BC1) or 16 (BC7). A chunk holds whole block rows and is decoded on its own, starting from a fresh copy of the
model.

A chunk is one byte, the dictionary setting (1 = both move-to-front dictionaries, 2 = only the index-pattern
dictionary), followed by the bytes of the range coder (`lnnsr_max/rangecoder.py`, the carry-propagating range
coder of LZMA, 32-bit range, all symbols in units of 2^-16). What the range coder holds, symbol by symbol, is
defined by `code_bc7` and `code_bc1` in `lnnsr_max/model.py`: every symbol's probability depends on what was
decoded before it, so the code is the specification, as for any context-mixing format.

## Model (`.npz`)

A NumPy `.npz` archive: `format` ("bc1" or "bc7"), `trained`, `id` (64-bit), the adaptive frequency tables
`t_<name>` (float64, contexts x alphabet, as `SHAPES_BC7` / `SHAPES_BC1` in `lnnsr_max/model.py`) and the endpoint
mixer: `ecm_ct` (float32 probabilities, 10 x 2^20), `ecm_cn` (uint8 counts), `ecm_mw` (float64 weights,
16384 x 10) and `ecm_off` (contexts switched off). The id is the first 8 bytes of a BLAKE2b hash of the format, the
table size, the switched-off contexts and, for a trained model, all tables (`Model._compute_id` in
`lnnsr_max/codec.py`).
