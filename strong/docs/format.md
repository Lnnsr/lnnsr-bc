# bcmix file formats

All integers are little-endian. "varint" is unsigned LEB128.

## Compressed texture (`.bcmx`)

| offset | size | field |
|---|---|---|
| 0 | 4 | magic `BCMX` |
| 4 | 1 | version, 1 |
| 5 | 1 | format: 1 = BC1, 4 = BC4, 5 = BC5, 7 = BC7 |
| 6 | 1 | flags: bit 0 = sRGB, bit 1 = zstd payload; other bits 0 |
| 7 | 1 | 0 |
| 8 | 4 | width in texels, 1 to 65536 |
| 12 | 4 | height in texels, 1 to 65536 |
| 16 | 8 | id of the model the payload was coded with (0 for a zstd payload) |
| 24 | | payload |

The texture is one mip level of `ceil(width / 4) x ceil(height / 4)` blocks in raster order, 8 bytes per block
(BC1, BC4) or 16 (BC5, BC7). The sRGB flag is carried through for the caller; the codec ignores it.

A **zstd payload** is exactly one zstd frame that declares its content size and holds the blocks; the model id of
such a file is 0. The encoder writes one when it is smaller than the model payload.

A **model payload** is:

| field | |
|---|---|
| varint | size of the table section |
| varint x N | size of every stream |
| bytes | the table section |
| bytes | the N streams, in order |

with N = `bh * ceil(bw / 512)` pass-1 streams (block row by block row, and within a row segment by segment) followed
by `4 * bh` pass-2 streams (one per texel row).

### Table section

A bit stream (least significant bit first) holding, for every context of every table group in order (pass-1 groups,
then pass-2 groups; see `pass1_specs` / `pass2_specs` in `src/bc7/model.hpp` and `src/bcn/model.hpp`), one bit:
0 = use the model's prior table, 1 = an own table follows. An own table over an alphabet of A symbols is

* gamma(k + 1), where k >= 1 is the number of symbols with a non-zero frequency;
* for each of these symbols in increasing order: gamma(distance to the previous one; the first counts from -1),
  then, except for the last, gamma(frequency). The last symbol's frequency is the remainder of the total.

gamma(v) is the Elias gamma code: floor(log2 v) zero bits, then v from its most significant bit. Pass-1 tables total
2^12, pass-2 tables 2^10.

### Streams

Both stream kinds are rANS streams whose decoder state starts with the stream's first four bytes.

* **Pass 1** (block headers and endpoints): 32-bit state in [2^23, 2^31), renormalized a byte at a time; state
  bytes are big-endian. Table symbols use 12-bit frequencies; endpoint bits use the model's probability in 1/4096;
  raw bits (reserved BC7 blocks) use frequency 1 at their own width.
* **Pass 2** (indices): 32-bit state in [2^16, 2^32), renormalized 16 bits at a time; the first word pair is the
  high half, then the low half of the state; words are little-endian. Symbols use 10-bit frequencies.

An adaptive slot of the endpoint model holds bit counts n0 and n1 (16 bits each). Its probability of a 1 bit, in
1/4096, is computed in exactly this order (`count_probability` in `src/mixer.hpp`):

1. q = (5 n1 + 2) / (5 (n0 + n1) + 4), one IEEE single-precision division rounded to nearest. Both operands are
   integers below 2^24, so they are exact in single precision.
2. p = trunc(4096 q). The multiplication is exact; the conversion truncates.
3. p is clamped to [1, 4095].

In rare cases p differs from the rational floor(4096 (5 n1 + 2) / (5 (n0 + n1) + 4)); version 1 is defined by the
rounded quotient. A decoder on an API whose division is not correctly rounded (Direct3D and Vulkan allow 2.5 ULP)
can compute the same p with integers only (`count_probability_integer` in `src/mixer.hpp`):

1. a = 5 n1 + 2 and b = 5 (n0 + n1) + 4, so 0 < a < b < 2^24.
2. Find the s >= 0 with a 2^s < b <= a 2^(s+1).
3. m = floor(a 2^(24+s) / b), rounded half to even by its remainder (64-bit integers suffice).
4. p = floor(m / 2^(12+s)), clamped to [1, 4095].

This gives the same p as the single-precision formula for all 2^32 pairs of 16-bit counts;
`tools/probability_check.cpp` (built as `bcmix_probability_check`) checks every pair.

What each stream holds, symbol by symbol, is defined by the model code: `code_header` and the endpoint lane
(`src/*/endpoints.hpp`) for pass 1, `code_texel` for pass 2, in the order given in `src/passes.hpp`. Every symbol's
probability depends on what was decoded before it, so the code is the specification, as for any context-mixing
format. In short:

* Pass 1 runs over bands of 32 block rows and segments of 512 block columns, each with its own adaptive model state
  (and so decodable in parallel). Within a band, block row j codes column `s - j` at step s. Per block:
  * every block but the first of its segment starts with a copy symbol: 0, or the distance d <= 16 of an identical
    block to the left in the segment, which the block then copies;
  * otherwise BC7 codes the block header (mode, partition, rotation, p-bits); a block of the reserved mode 8 then
    codes its 16 bytes as raw 8-bit values and nothing else;
  * an index-copy symbol follows: in BC7 when an earlier block of the segment has the same mode and partition
    (candidates: up to 4 such blocks among the 16 to the left, else the last such block), in BC1 / BC4 / BC5 for
    every block but the first of its segment (the distance of a block with identical indices);
  * then the endpoint values, bit by bit with a logistic mix of four context models. All rows of a band code their
    endpoint bits of a step in lockstep: every row predicts from the shared state, then every row updates it.
* Pass 2 runs over bands of 16 texel rows, row by row. Each texel's indices are coded with a context built from the
  median-edge prediction of the decoded neighbor pixels, projected onto the block's palette. Blocks that copy their
  indices take them from the source block instead.

## Model (`.bcmm`)

| offset | size | field |
|---|---|---|
| 0 | 8 | magic `BCMXMODL` |
| 8 | 1 | version, 1 |
| 9 | 1 | format |
| 10 | 2 | 0 |
| 12 | 8 | id: FNV-1a (64-bit) of the uncompressed payload |
| 20 | 8 | uncompressed payload size |
| 28 | | the payload, one zstd frame |

The payload is: the format byte; the candidate ranking of the endpoint model (2 x selector contexts x 8 bytes:
candidate order, then error buckets); the static tables (4 x 2^20 signed 16-bit stretched probabilities); the prior
frequencies of every pass-1 and then every pass-2 table (16 bits per symbol, every context summing to its total,
no zero frequency).
