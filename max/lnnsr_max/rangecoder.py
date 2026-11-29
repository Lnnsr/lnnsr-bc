# SPDX-License-Identifier: MIT
"""Range coder (the carry-propagating coder of LZMA) for the LNNSR-max model, in numba.

The coder state is an int64 array `rc` and a byte buffer `buf`:
  rc[0] low (encoder) / unused     rc[1] range        rc[2] cache (encoder)
  rc[3] cache size (encoder)       rc[4] position in buf
  rc[5] status: 0 ok, 1 output buffer full (encoder), other values are set by the model (see model.py)
  rc[6] code (decoder)             rc[7] number of valid bytes in buf (decoder)
Every symbol is coded as an interval [start, start + freq) of a total of 2^shift. The decoder reads zeros past the
end of its input, so a corrupt stream decodes to wrong symbols but never reads outside the buffer.
"""
import numpy as np
from numba import njit

TOP = 1 << 24
MASK32 = 0xFFFFFFFF
STATE_WORDS = 8


def new_encoder(capacity):
    rc = np.zeros(STATE_WORDS, np.int64)
    rc[1] = MASK32
    rc[3] = 1
    return rc, np.zeros(capacity, np.uint8)


def new_decoder(data):
    buf = np.frombuffer(bytes(data), np.uint8).copy() if not isinstance(data, np.ndarray) else data
    rc = np.zeros(STATE_WORDS, np.int64)
    rc[7] = buf.shape[0]
    rc_init_decoder(rc, buf)
    return rc, buf


@njit(cache=True)
def _shift_low(rc, buf):
    low = rc[0]
    if low < 0xFF000000 or low > MASK32:
        carry = low >> 32
        temp = rc[2]
        while True:
            pos = rc[4]
            if pos < buf.shape[0]:
                buf[pos] = (temp + carry) & 0xFF
            else:
                rc[5] = 1
            rc[4] = pos + 1
            temp = 0xFF
            rc[3] -= 1
            if rc[3] == 0:
                break
        rc[2] = (low >> 24) & 0xFF
    rc[3] += 1
    rc[0] = (low & 0x00FFFFFF) << 8


@njit(cache=True)
def rc_encode(rc, buf, start, freq, shift):
    r = rc[1] >> shift
    rc[0] += r * start
    rc[1] = r * freq
    while rc[1] < TOP:
        rc[1] <<= 8
        _shift_low(rc, buf)


@njit(cache=True)
def rc_finish(rc, buf):
    """Flushes the encoder; returns the number of bytes written (rc[5] == 1 if the buffer was too small)."""
    for _ in range(5):
        _shift_low(rc, buf)
    return rc[4]


@njit(cache=True)
def _next(rc, buf):
    pos = rc[4]
    rc[4] = pos + 1
    if pos < rc[7]:
        return np.int64(buf[pos])
    return np.int64(0)


@njit(cache=True)
def rc_init_decoder(rc, buf):
    rc[1] = MASK32
    rc[6] = 0
    for _ in range(5):
        rc[6] = ((rc[6] << 8) | _next(rc, buf)) & MASK32


@njit(cache=True)
def rc_decode_value(rc, shift):
    """The coded value in [0, 2^shift) and the range step r; follow with rc_consume(rc, buf, r, start, freq)."""
    r = rc[1] >> shift
    v = rc[6] // r
    top = (np.int64(1) << shift) - 1
    if v > top:   # only a corrupt stream gets here
        v = top
    return v, r


@njit(cache=True)
def rc_consume(rc, buf, r, start, freq):
    rc[6] -= r * start
    rc[1] = r * freq
    while rc[1] < TOP:
        rc[1] <<= 8
        rc[6] = ((rc[6] << 8) | _next(rc, buf)) & MASK32
