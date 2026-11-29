# SPDX-License-Identifier: MIT
"""The LNNSR-max model (numba): one coding pass over the blocks of a BC7 or BC1 texture in raster order.

The same functions serve three purposes, chosen by `op`:
  OP_COST    add up the ideal code length (sum of -log2 p) of every symbol, as the paper reports it (training and
             `estimate` use this);
  OP_ENCODE  also code every symbol with the range coder (rangecoder.py);
  OP_DECODE  decode every symbol and write it into the block arrays, which then hold the texture.
Every probability depends only on symbols coded before it, so the decoder computes exactly what the encoder did.

Per block (BC7): mode | (dictionary mode 1) the rank of the block in a move-to-front list of recent distinct
blocks, which on a hit gives partition, rotation, p-bits and endpoints | partition, rotation, p-bits | endpoints,
bit by bit with a logistic mix of NE hashed context models (_code_endpoints) | the rank of the block's index pattern
in a second list | the indices, each with a context from the MED prediction of the decoded neighbour pixels,
projected onto the block's palette. BC1 has no mode, partition, rotation or p-bits.

Symbols use adaptive frequency tables (KT estimator, counts halved above LIMIT). For the range coder their
probabilities are quantized to a total of 2^16, and mixer probabilities to 1/65536.

Cost fields, BC7: mode, part, rot, endp, pbit, idx, idx2, dict, idict, raw.  BC1: endp, idx, dict, idict.
"""
import numpy as np
from numba import njit

from .rangecoder import rc_consume, rc_decode_value, rc_encode

OP_COST, OP_ENCODE, OP_DECODE = 0, 1, 2
ERR_COLLISION = 2   # rc[5]: two different blocks with the same dictionary key (encoder)
ERR_CORRUPT = 3     # rc[5]: a dictionary rank that does not exist (decoder)

ALPHA = 0.5
LIMIT = 4096.0
DICT_K = 512          # entries of each move-to-front dictionary
NC = 8                # candidate predictions of an endpoint value
DECAY = 0.92          # decay of the candidates' error averages
NE = 10               # contexts of the endpoint mixer
E_BITS = 20           # default: 2^20 slots per context
E_LR = 0.003          # mixer learning rate
E_NMIX = 8 * 4 * 2 * 256
G1 = np.int64(-7046029254386353131)
G2 = np.int64(0x2545F4914F6CDD1D)
FNV_OFFSET = np.int64(1469598103934665603)
FNV_PRIME = np.int64(1099511628211)
SCALE = 16            # range coder: frequencies and probabilities in 1/2^16
TOTAL = 1 << SCALE

# BC7 modes: subsets, colour bits, alpha bits, index bits, second index bits, p-bits
MT = np.array([
    [3, 4, 0, 3, 0, 6],
    [2, 6, 0, 3, 0, 2],
    [3, 5, 0, 2, 0, 0],
    [2, 7, 0, 2, 0, 4],
    [1, 5, 6, 2, 3, 0],
    [1, 7, 8, 2, 2, 0],
    [1, 7, 7, 4, 0, 2],
    [2, 5, 5, 2, 0, 4],
], np.int64)
W2 = np.array([0, 21, 43, 64], np.int64)
W3 = np.array([0, 9, 18, 27, 37, 46, 55, 64], np.int64)
W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int64)

# Adaptive tables: (contexts, alphabet)
SHAPES_BC7 = {
    "mode": (81, 9),
    "part": (8 * 65, 64),
    "rot": (8 * 9, 8),
    "pbit": (8 * 6 * 3, 2),
    "idx": (8 * 2 * 16 * 3 * 17, 16),
    "idx2": (8 * 2 * 16 * 3 * 17, 16),
    "dict": (8 * 4, DICT_K + 1),
    "idict": (8 * 4, DICT_K + 1),
}
SHAPES_BC1 = {
    "idx": (2 * 2 * 4 * 3 * 5, 4),
    "dict": (4, DICT_K + 1),
    "idict": (4, DICT_K + 1),
}
FIELDS_BC7 = ["mode", "part", "rot", "endp", "pbit", "idx", "idx2", "dict", "idict", "raw"]
FIELDS_BC1 = ["endp", "idx", "dict", "idict"]


def new_ecm(bits=E_BITS, off=None):
    """Endpoint mixer: probability and count tables of 2^bits slots per context, weights. off[j]: context j unused."""
    return (np.full((NE, 1 << bits), 0.5, np.float32), np.zeros((NE, 1 << bits), np.uint8),
            np.full((E_NMIX, NE), 0.3, np.float64),
            np.zeros(NE, np.bool_) if off is None else np.asarray(off, np.bool_))


# ------------------------------------------------------------------------------------------------ small helpers

@njit(cache=True)
def _sym(f, ctx, s, K, update, op, rc, buf, fq):
    """Codes symbol s (decodes it with OP_DECODE) in context ctx of table f with alphabet K. Returns (s, bits)."""
    row = f[ctx]
    tot = 0.0
    for i in range(K):
        tot += row[i]
    if op != OP_COST:
        scale = TOTAL / (tot + ALPHA * K)
        total = 0
        big = 0
        for i in range(K):
            q = np.int64((row[i] + ALPHA) * scale)
            if q < 1:
                q = 1
            fq[i] = q
            total += q
            if q > fq[big]:
                big = i
        d = TOTAL - total
        if d >= 0:
            fq[big] += d
        else:   # rounding rare symbols up overshot the total: take it from the largest frequencies
            while d < 0:
                big = 0
                for i in range(K):
                    if fq[i] > fq[big]:
                        big = i
                fq[big] -= 1
                d += 1
        if op == OP_ENCODE:
            start = 0
            for i in range(s):
                start += fq[i]
            rc_encode(rc, buf, start, fq[s], SCALE)
        else:
            v, r = rc_decode_value(rc, SCALE)
            start = 0
            s = K - 1
            for i in range(K):
                if v < start + fq[i]:
                    s = i
                    break
                start += fq[i]
            rc_consume(rc, buf, r, start, fq[s])
    p = (row[s] + ALPHA) / (tot + ALPHA * K)
    if update:
        row[s] += 1.0
        if tot + 1.0 > LIMIT:
            for i in range(K):
                row[i] *= 0.5
    return s, -np.log2(p)


@njit(cache=True)
def _raw(v, bits, op, rc, buf):
    """A uniformly distributed value of `bits` bits."""
    if op == OP_ENCODE:
        rc_encode(rc, buf, v, 1, bits)
    elif op == OP_DECODE:
        v, r = rc_decode_value(rc, bits)
        rc_consume(rc, buf, r, v, 1)
    return v


@njit(cache=True)
def _bit(bit, p, op, rc, buf):
    """A binary symbol with P(1) = p."""
    if op != OP_COST:
        p1 = np.int64(p * TOTAL)
        if p1 < 1:
            p1 = 1
        if p1 > TOTAL - 1:
            p1 = TOTAL - 1
        f0 = TOTAL - p1
        if op == OP_ENCODE:
            if bit:
                rc_encode(rc, buf, f0, p1, SCALE)
            else:
                rc_encode(rc, buf, 0, f0, SCALE)
        else:
            v, r = rc_decode_value(rc, SCALE)
            bit = 1 if v >= f0 else 0
            if bit:
                rc_consume(rc, buf, r, f0, p1)
            else:
                rc_consume(rc, buf, r, 0, f0)
    return bit


@njit(cache=True)
def _rank_bucket(r):
    if r == 0:
        return 0
    if r < 0:
        return 3
    if r < 16:
        return 1
    return 2


@njit(cache=True)
def _mtf_find(keys, modes, cnt, key, m):
    """Rank of key among the entries with mode m (and its slot), or (-1, -1)."""
    r = 0
    for i in range(cnt):
        if modes[i] == m:
            if keys[i] == key:
                return r, i
            r += 1
    return -1, -1


@njit(cache=True)
def _mtf_slot(modes, cnt, rank, m):
    """Slot of the entry of rank `rank` among those with mode m, or -1."""
    r = 0
    for i in range(cnt):
        if modes[i] == m:
            if r == rank:
                return i
            r += 1
    return -1


@njit(cache=True)
def _mtf_front(keys, modes, src, cnt, slot, key, m, b):
    """Moves slot (a new entry if slot < 0) to the front; its source block becomes b. Returns the new count."""
    K = keys.shape[0]
    if slot < 0:
        slot = cnt if cnt < K else K - 1
        if cnt < K:
            cnt += 1
    for i in range(slot, 0, -1):
        keys[i] = keys[i - 1]
        modes[i] = modes[i - 1]
        src[i] = src[i - 1]
    keys[0] = key
    modes[0] = m
    src[0] = b
    return cnt


@njit(cache=True)
def _expand8(v, w):
    if w == 0:
        return 255
    x = v << (8 - w)
    return x | (x >> w)


@njit(cache=True)
def _unq(v, bits, has_p, p):
    if bits == 0:
        return 255
    if has_p:
        v = (v << 1) | p
        bits += 1
    x = v << (8 - bits)
    return x | (x >> bits)


@njit(cache=True)
def _med3(a, t, d):
    hi = max(a, t)
    lo = min(a, t)
    if d >= hi:
        return lo
    if d <= lo:
        return hi
    return a + t - d


@njit(cache=True)
def _q(v8, w, hp):
    """8-bit value -> nearest w-bit endpoint code (ignoring the p-bit LSB)."""
    if v8 < 0:
        v8 = 0
    if v8 > 255:
        v8 = 255
    bits = w + hp
    q = (v8 * ((1 << bits) - 1) + 127) // 255
    return q >> hp


@njit(cache=True)
def _ebucket(e):
    if e < 2.0:
        return 0
    if e < 6.0:
        return 1
    if e < 16.0:
        return 2
    return 3


@njit(cache=True)
def _hasp(m, c):
    if c == 3 and (m == 4 or m == 5):
        return 0
    return 1 if (m == 0 or m == 1 or m == 3 or m == 6 or m == 7) else 0


@njit(cache=True)
def _hh(h, x):
    h = (h ^ np.int64(x)) * G1
    return h ^ (h >> 31)


@njit(cache=True)
def _ep8_value(m, c, e, v, Pb):
    """8-bit value of BC7 endpoint value v (channel c, endpoint e) of a block of mode m with p-bits Pb."""
    cb, ab = MT[m, 1], MT[m, 2]
    if c < 3:
        bits = cb
    else:
        bits = ab if ab > 0 else (cb if m >= 6 else 0)
    if m == 1:
        hp = True
        pv = Pb[e // 2]
    elif m == 0 or m == 3 or m == 6 or m == 7:
        hp = True
        pv = Pb[e]
    else:
        hp = False
        pv = 0
    if c == 3 and (m == 4 or m == 5):
        hp = False
    return _unq(v, bits, hp, pv) if bits > 0 else 255


@njit(cache=True)
def _block_ep8(m, E, P, b, out):
    ns = MT[m, 0]
    for c in range(4):
        for e in range(6):
            out[c, e] = 255
    for c in range(4):
        for e in range(2 * ns):
            out[c, e] = _ep8_value(m, c, e, E[b, c, e], P[b])


@njit(cache=True)
def _med(img, x, y, c):
    """MED prediction of channel c at texel (x, y) from the decoded left, top and top-left texels."""
    hasL = x > 0
    hasT = y > 0
    if hasL and hasT:
        a = np.int64(img[y, x - 1, c])
        b = np.int64(img[y - 1, x, c])
        d = np.int64(img[y - 1, x - 1, c])
        hi = max(a, b)
        lo = min(a, b)
        if d >= hi:
            return lo
        if d <= lo:
            return hi
        return a + b - d
    if hasL:
        return np.int64(img[y, x - 1, c])
    if hasT:
        return np.int64(img[y - 1, x, c])
    return np.int64(128)


@njit(cache=True)
def _predict_index(img, x, y, pal, npal, chmask, pr):
    """The palette entry nearest to the MED-predicted colour, and a confidence bucket (0 = close)."""
    for c in range(4):
        pr[c] = _med(img, x, y, c) if chmask[c] else 0
    best = 1 << 60
    second = 1 << 60
    bi = 0
    for k in range(npal):
        d = 0
        for c in range(4):
            if chmask[c]:
                t = pr[c] - pal[k, c]
                d += t * t
        if d < best:
            second = best
            best = d
            bi = k
        elif d < second:
            second = d
    step = 0
    for c in range(4):
        if chmask[c]:
            t = pal[npal - 1, c] - pal[0, c]
            step += t * t
    if step == 0:
        return 0, 0
    step = step // ((npal - 1) * (npal - 1)) + 1
    if best * 16 <= step:
        conf = 0
    elif best * 2 <= step:
        conf = 1
    else:
        conf = 2
    return bi, conf


# ------------------------------------------------------------------------------------------------ endpoint mixer

@njit(cache=True)
def _ecm_symbol(sym, nb, cv, CT, CN, MW, base, update, OFF, st, hs, op, rc, buf):
    """Codes the nb-bit value sym, most significant bit first. Returns (sym, bits)."""
    cost = 0.0
    node = 1
    mask = CT.shape[1] - 1
    for i in range(nb - 1, -1, -1):
        bit = (sym >> i) & 1
        dot = 0.0
        ws = base * 256 + node
        for j in range(NE):
            if OFF[j]:
                st[j] = 0.0
                continue
            h = (cv[j] + np.int64(node)) * G2
            h = (h ^ (h >> 29)) & mask
            hs[j] = h
            p = CT[j, h]
            p = min(max(p, 1e-4), 1 - 1e-4)
            st[j] = np.log(p / (1 - p))
            dot += MW[ws, j] * st[j]
        dot = min(max(dot, -40.0), 40.0)
        p = 1.0 / (1.0 + np.exp(-dot))
        p = min(max(p, 1e-5), 1 - 1e-5)
        bit = _bit(bit, p, op, rc, buf)
        cost += -np.log2(p if bit else 1 - p)
        if update:
            err = bit - p
            for j in range(NE):
                if OFF[j]:
                    continue
                MW[ws, j] += E_LR * err * st[j]
                h = hs[j]
                n_ = CN[j, h]
                rate = 1.0 / (n_ + 1.5)
                if rate < 1.0 / 128:
                    rate = 1.0 / 128
                CT[j, h] += (bit - CT[j, h]) * rate
                if n_ < 255:
                    CN[j, h] = n_ + 1
        node = node * 2 + bit
    return node - (1 << nb), cost


@njit(cache=True)
def _code_endpoints(m, nsub, nch, widths, hps, V8, Eq, S8, haveS, ptype, SL, ST, nbmask, err, CT, CN, MW,
                    update, RA, okA, RB, okB, OFF, bc1, Pb, cand, valid, cv, st, hs, op, rc, buf):
    """Codes the endpoint values Eq of one block. V8 holds their 8-bit values (when decoding it is filled as the
    values are decoded, and must start at 255 for BC7, 0 for BC1). Returns bits."""
    bits = 0.0
    eqA = okA
    eqB = okB
    p1 = -1
    p2 = -1
    for s in range(nsub):
        swap = False
        hrec = np.int64(m * 7 + 1)
        for e01 in range(2):
            e = 2 * s + e01
            if e01 == 1 and haveS:
                d0 = 0
                d1 = 0
                for c in range(nch):
                    d0 += abs(V8[c, 2 * s] - S8[s, c, 0])
                    d1 += abs(V8[c, 2 * s] - S8[s, c, 1])
                swap = d1 < d0
            for c in range(nch):
                w = widths[c]
                if w == 0:
                    continue
                for k in range(NC):
                    valid[k] = False
                ee = (1 - e01) if swap else e01
                sp = S8[s, c, ee]
                if haveS:
                    cand[0] = sp
                    valid[0] = True
                    if c >= 1 and c < 3:
                        cand[1] = sp + (V8[c - 1, e] - S8[s, c - 1, ee])
                        valid[1] = True
                    if e01 == 1:
                        cand[3] = V8[c, e - 1] + (sp - S8[s, c, 1 - ee])
                        valid[3] = True
                if c >= 1 and c < 3:
                    cand[4] = V8[c - 1, e]
                    valid[4] = True
                    if e01 == 1:
                        cand[2] = V8[c, e - 1] + (V8[c - 1, e] - V8[c - 1, e - 1])
                        valid[2] = True
                if e01 == 1:
                    cand[5] = V8[c, e - 1]
                    valid[5] = True
                if e01 == 0 and s > 0:
                    cand[6] = V8[c, e - 2]
                    valid[6] = True
                if c == 3:
                    cand[7] = 255
                    valid[7] = True
                sc = ((m * 8) + (c * 2 + e01)) * 4 + ptype
                best = -1
                be = 1e30
                for k in range(NC):
                    if valid[k] and err[sc, k] < be:
                        be = err[sc, k]
                        best = k
                pred8 = cand[best] if best >= 0 else 128
                if best < 0:
                    be = 1e9
                hp = hps[c]
                pred = _q(pred8, w, hp)
                base = (m * 4 + c) * 2 + e01
                k0 = np.int64(base * 64 + w)
                cv[0] = _hh(_hh(_hh(k0, 1), pred), ptype * 4 + _ebucket(be))
                cv[1] = _hh(_hh(k0, 2), p1)
                cv[2] = _hh(_hh(_hh(k0, 3), p1), p2)
                if c >= 1 and c < 3:
                    x = _hh(_hh(k0, 4), V8[c - 1, e])
                    cv[3] = _hh(x, V8[c - 2, e] >> 2 if c >= 2 else -1)
                else:
                    cv[3] = _hh(_hh(k0, 4), V8[c, e - 1] if e01 == 1 else (V8[2, e] if c == 3 else -1))
                if e01 == 1:
                    cv[4] = _hh(_hh(_hh(k0, 5), Eq[c, e - 1]),
                                (V8[c - 1, e] - V8[c - 1, e - 1]) >> 2 if (c >= 1 and c < 3) else 999)
                else:
                    cv[4] = _hh(_hh(_hh(k0, 5), _q(sp, w, hp) if haveS else -1), _q(cand[6], w, hp) if valid[6] else -1)
                cv[5] = _hh(_hh(_hh(k0, 6), _q(SL[s, c, ee], w, hp) if (nbmask & 1) else -1),
                            _q(ST[s, c, ee], w, hp) if (nbmask & 2) else -1)
                cv[6] = _hh(k0, 7)
                cv[7] = _hh(_hh(k0, 8), hrec)
                cv[8] = _hh(_hh(_hh(k0, 9), RA[c, e] if okA else -1), (1 if eqA else 0) + (2 if okA else 0))
                cv[9] = _hh(_hh(_hh(k0, 10), RB[c, e] if okB else -1), (1 if eqB else 0) + (2 if okB else 0)
                            + 4 * (1 if (okA and okB and RA[c, e] == RB[c, e]) else 0))
                v, vbits = _ecm_symbol(Eq[c, e], w, cv, CT, CN, MW, base, update, OFF, st, hs, op, rc, buf)
                bits += vbits
                if op == OP_DECODE:
                    Eq[c, e] = v
                    V8[c, e] = _expand8(v, w) if bc1 else _ep8_value(m, c, e, v, Pb)
                if okA:
                    eqA = eqA and v == RA[c, e]
                if okB:
                    eqB = eqB and v == RB[c, e]
                hrec = _hh(hrec, v)
                p2 = p1
                p1 = v
                vv = V8[c, e]
                for k in range(NC):
                    if valid[k]:
                        err[sc, k] = err[sc, k] * DECAY + (1.0 - DECAY) * abs(cand[k] - vv)
    return bits


# ------------------------------------------------------------------------------------------------ BC7

@njit(cache=True)
def _bc7_key(part, rot, E, P, b):
    key = FNV_OFFSET
    key = (key ^ part[b]) * FNV_PRIME
    key = (key ^ rot[b]) * FNV_PRIME
    for c in range(4):
        for e in range(6):
            key = (key ^ E[b, c, e]) * FNV_PRIME
    for k in range(6):
        key = (key ^ P[b, k]) * FNV_PRIME
    return key


@njit(cache=True)
def _bc7_index_key(pt, I1, I2, b):
    key = FNV_OFFSET
    key = (key ^ pt) * FNV_PRIME
    for t in range(16):
        key = (key ^ (I1[b, t] * 16 + I2[b, t])) * FNV_PRIME
    return key


@njit(cache=True)
def code_bc7(mode, part, rot, E, P, I1, I2, raw, bw, subsets, anchor,
             fm, fp, fr, fb, fi, fj, fd, fdi, update, use_dict, CT, CN, MW, OFF, op, rc, buf):
    """Codes the BC7 blocks (fields as in bc.parse_bc7, int64 arrays; filled in when decoding). use_dict: 0 none,
    1 both dictionaries, 2 index dictionary only. Returns the ideal bits per field (FIELDS_BC7)."""
    n = mode.shape[0]
    bh = n // bw
    W = bw * 4
    img = np.zeros((bh * 4, W, 4), np.uint8)
    cost = np.zeros(10)
    dkeys = np.zeros(DICT_K, np.int64)
    dmodes = np.zeros(DICT_K, np.int64)
    dsrc = np.zeros(DICT_K, np.int64)
    dcnt = 0
    ikeys = np.zeros(DICT_K, np.int64)
    imodes = np.zeros(DICT_K, np.int64)
    isrc = np.zeros(DICT_K, np.int64)
    icnt = 0
    prev_rank = -1
    prev_irank = -1
    ep8all = np.zeros((n, 4, 6), np.int64)
    err = np.zeros((8 * 8 * 4, NC))
    pal1 = np.zeros((3, 16, 4), np.int64)
    pal2 = np.zeros((3, 16, 4), np.int64)
    chm1 = np.zeros(4, np.bool_)
    chm2 = np.zeros(4, np.bool_)
    S8 = np.zeros((3, 4, 2), np.int64)
    SL = np.zeros((3, 4, 2), np.int64)
    ST = np.zeros((3, 4, 2), np.int64)
    lastm = np.full(8 * 64, -1, np.int64)
    widths = np.zeros(4, np.int64)
    hps = np.zeros(4, np.int64)
    Eq = np.zeros((4, 6), np.int64)
    fq = np.zeros(DICT_K + 1, np.int64)
    pr = np.zeros(4, np.int64)
    cand = np.zeros(NC, np.int64)
    valid = np.zeros(NC, np.bool_)
    cv = np.zeros(NE, np.int64)
    st = np.zeros(NE)
    hs = np.zeros(NE, np.int64)
    decoding = op == OP_DECODE
    for b in range(n):
        bx = b % bw
        by = b // bw
        L = b - 1 if bx > 0 else -1
        T = b - bw if b >= bw else -1
        TL = b - bw - 1 if (bx > 0 and b >= bw) else -1
        mL = mode[L] if L >= 0 else 8
        mT = mode[T] if T >= 0 else 8
        m, c0 = _sym(fm, mL * 9 + mT, mode[b], 9, update, op, rc, buf, fq)
        mode[b] = m
        cost[0] += c0
        if m == 8:   # reserved mode: the 16 bytes as they are
            cost[9] += 128.0
            for k in range(16):
                raw[b, k] = _raw(raw[b, k], 8, op, rc, buf)
            continue
        ns, cb, ab, ib, ib2, npb = MT[m, 0], MT[m, 1], MT[m, 2], MT[m, 3], MT[m, 4], MT[m, 5]
        hit = False
        dslot = -1
        if use_dict == 1:
            r = -1
            if not decoding:
                r, dslot = _mtf_find(dkeys, dmodes, dcnt, _bc7_key(part, rot, E, P, b), m)
            sym, c0 = _sym(fd, m * 4 + _rank_bucket(prev_rank), r if r >= 0 else DICT_K, DICT_K + 1, update, op,
                           rc, buf, fq)
            cost[7] += c0
            if decoding and sym < DICT_K:
                r = sym
                dslot = _mtf_slot(dmodes, dcnt, r, m)
                if dslot < 0:
                    rc[5] = ERR_CORRUPT
                    return cost
            prev_rank = r
            hit = r >= 0
            if hit:
                s0 = dsrc[dslot]
                if decoding:
                    part[b] = part[s0]
                    rot[b] = rot[s0]
                    for c in range(4):
                        for e in range(6):
                            E[b, c, e] = E[s0, c, e]
                    for k in range(6):
                        P[b, k] = P[s0, k]
                else:   # the keys are hashes: check that the blocks really are equal
                    equal = part[b] == part[s0] and rot[b] == rot[s0]
                    for c in range(4):
                        for e in range(6):
                            equal = equal and E[b, c, e] == E[s0, c, e]
                    for k in range(6):
                        equal = equal and P[b, k] == P[s0, k]
                    if not equal:
                        rc[5] = ERR_COLLISION
                        return cost
        if not hit:
            if ns > 1:
                pk = part[L] if (L >= 0 and mL == m) else 64
                pbits = 4 if m == 0 else 6
                v, c0 = _sym(fp, m * 65 + pk, part[b], 1 << pbits, update, op, rc, buf, fq)
                part[b] = v
                cost[1] += c0
            if m == 4 or m == 5:
                rk = rot[L] if (L >= 0 and mL == m) else 8
                v, c0 = _sym(fr, m * 9 + rk, rot[b], 8 if m == 4 else 4, update, op, rc, buf, fq)
                rot[b] = v
                cost[2] += c0
            for k in range(npb):
                lp = P[L, k] if (L >= 0 and mL == m) else 2
                v, c0 = _sym(fb, (m * 6 + k) * 3 + lp, P[b, k], 2, update, op, rc, buf, fq)
                P[b, k] = v
                cost[4] += c0
        pt = part[b]
        sub = subsets[m, pt]
        if not hit:
            # spatial predictions in 8-bit colour, from the touching subset of the left, top and top-left blocks
            nb_ok = 0
            same = 0
            if L >= 0 and mL != 8:
                nb_ok += 1
                if mL == m and part[L] == pt:
                    same += 1
            if T >= 0 and mT != 8:
                nb_ok += 2
                if mT == m and part[T] == pt:
                    same += 2
            tl_ok = TL >= 0 and mode[TL] != 8
            for s in range(ns):
                t0 = 0
                for t in range(16):
                    if sub[t] == s:
                        t0 = t
                        break
                sL = 0
                sT = 0
                sTL = 0
                if nb_ok & 1:
                    sL = subsets[mL, part[L] if MT[mL, 0] > 1 else 0][(t0 // 4) * 4 + 3]
                if nb_ok & 2:
                    sT = subsets[mT, part[T] if MT[mT, 0] > 1 else 0][12 + t0 % 4]
                if tl_ok:
                    mTL = mode[TL]
                    sTL = subsets[mTL, part[TL] if MT[mTL, 0] > 1 else 0][15]
                for c in range(4):
                    for e01 in range(2):
                        SL[s, c, e01] = ep8all[L, c, 2 * sL + e01] if (nb_ok & 1) else 0
                        ST[s, c, e01] = ep8all[T, c, 2 * sT + e01] if (nb_ok & 2) else 0
                        if nb_ok == 3 and tl_ok:
                            S8[s, c, e01] = _med3(ep8all[L, c, 2 * sL + e01], ep8all[T, c, 2 * sT + e01],
                                                  ep8all[TL, c, 2 * sTL + e01])
                        elif nb_ok & 1:
                            S8[s, c, e01] = ep8all[L, c, 2 * sL + e01]
                        elif nb_ok & 2:
                            S8[s, c, e01] = ep8all[T, c, 2 * sT + e01]
            if nb_ok == 0:
                ptype = 3
            elif same == 3:
                ptype = 0
            elif same > 0:
                ptype = 1
            else:
                ptype = 2
            nch = 4 if (ab > 0 or m >= 6) else 3
            for c in range(4):
                widths[c] = cb if c < 3 else (ab if ab > 0 else (cb if m >= 6 else 0))
                hps[c] = _hasp(m, c)
                for e in range(6):
                    Eq[c, e] = 0 if decoding else E[b, c, e]
            V8 = ep8all[b]
            if decoding:
                for c in range(4):
                    for e in range(6):
                        V8[c, e] = 255
            else:
                _block_ep8(m, E, P, b, V8)
            ra = L if (L >= 0 and mL == m and part[L] == pt) else lastm[m * 64 + pt]
            okA = ra >= 0
            okB = T >= 0 and mT == m and part[T] == pt
            cost[3] += _code_endpoints(m, ns, nch, widths, hps, V8, Eq, S8, nb_ok > 0, ptype, SL, ST, nb_ok, err,
                                       CT, CN, MW, update, E[max(ra, 0)], okA, E[max(T, 0)], okB, OFF, False, P[b],
                                       cand, valid, cv, st, hs, op, rc, buf)
            if decoding:
                for c in range(4):
                    for e in range(6):
                        E[b, c, e] = Eq[c, e]
        _block_ep8(m, E, P, b, ep8all[b])
        if use_dict == 1:
            dcnt = _mtf_front(dkeys, dmodes, dsrc, dcnt, dslot, _bc7_key(part, rot, E, P, b), m, b)

        lastm[m * 64 + pt] = b
        # palettes from the endpoints
        ep8 = ep8all[b]
        rt = rot[b] & 3
        isel = rot[b] >> 2
        for c in range(4):
            chm1[c] = True
            chm2[c] = False
        n1 = 1 << ib
        n2 = 1 << ib2 if ib2 > 0 else 0
        wt1 = W2 if ib == 2 else (W3 if ib == 3 else W4)
        wt2 = W2 if ib2 == 2 else W3
        if m == 4 or m == 5:
            if m == 4 and isel == 1:
                for c in range(3):
                    chm1[c] = False
                    chm2[c] = True
                chm1[3] = True
                chm2[3] = False
            else:
                chm1[3] = False
                chm2[3] = True
        for s in range(ns):
            for k in range(n1):
                for c in range(4):
                    pal1[s, k, c] = ((64 - wt1[k]) * ep8[c, 2 * s] + wt1[k] * ep8[c, 2 * s + 1] + 32) >> 6
            for k in range(n2):
                for c in range(4):
                    pal2[s, k, c] = ((64 - wt2[k]) * ep8[c, 2 * s] + wt2[k] * ep8[c, 2 * s + 1] + 32) >> 6
        if rt > 0:
            cc = rt - 1
            for s in range(ns):
                for k in range(n1):
                    tmp = pal1[s, k, cc]
                    pal1[s, k, cc] = pal1[s, k, 3]
                    pal1[s, k, 3] = tmp
                for k in range(n2):
                    tmp = pal2[s, k, cc]
                    pal2[s, k, cc] = pal2[s, k, 3]
                    pal2[s, k, 3] = tmp
            tb = chm1[cc]
            chm1[cc] = chm1[3]
            chm1[3] = tb
            tb = chm2[cc]
            chm2[cc] = chm2[3]
            chm2[3] = tb

        ihit = False
        islot = -1
        if use_dict >= 1:
            r = -1
            if not decoding:
                r, islot = _mtf_find(ikeys, imodes, icnt, _bc7_index_key(pt, I1, I2, b), m)
            sym, c0 = _sym(fdi, m * 4 + _rank_bucket(prev_irank), r if r >= 0 else DICT_K, DICT_K + 1, update, op,
                           rc, buf, fq)
            cost[8] += c0
            if decoding and sym < DICT_K:
                r = sym
                islot = _mtf_slot(imodes, icnt, r, m)
                if islot < 0:
                    rc[5] = ERR_CORRUPT
                    return cost
            prev_irank = r
            ihit = r >= 0
            if ihit:
                s0 = isrc[islot]
                if decoding:
                    for t in range(16):
                        I1[b, t] = I1[s0, t]
                        I2[b, t] = I2[s0, t]
                else:
                    same_i = True
                    for t in range(16):
                        same_i = same_i and I1[b, t] == I1[s0, t] and I2[b, t] == I2[s0, t]
                    if not same_i:
                        rc[5] = ERR_COLLISION
                        return cost

        for which in range(2):
            nbits = ib if which == 0 else ib2
            if nbits == 0:
                continue
            I = I1 if which == 0 else I2
            f = fi if which == 0 else fj
            chm = chm1 if which == 0 else chm2
            for t in range(16):
                x = bx * 4 + (t % 4)
                y = by * 4 + (t // 4)
                s_t = sub[t] if which == 0 else 0
                pal = pal1[s_t] if which == 0 else pal2[0]
                npal = n1 if which == 0 else n2
                if not ihit:
                    anc = anchor[m, pt, t] if which == 0 else (1 if t == 0 else 0)
                    pi, conf = _predict_index(img, x, y, pal, npal, chm, pr)
                    if anc:
                        pi = min(pi, (npal >> 1) - 1)
                    lv = 16
                    if t % 4 > 0:
                        if which == 1 or sub[t - 1] == s_t:
                            lv = I[b, t - 1]
                    ctx = (((m * 2 + anc) * 16 + pi) * 3 + conf) * 17 + lv
                    v, c0 = _sym(f, ctx, I[b, t], 1 << (nbits - anc), update, op, rc, buf, fq)
                    I[b, t] = v
                    cost[5 + which] += c0
                k = I[b, t]
                for c in range(4):
                    if chm[c]:
                        img[y, x, c] = pal[k, c]
        if use_dict >= 1:
            icnt = _mtf_front(ikeys, imodes, isrc, icnt, islot, _bc7_index_key(pt, I1, I2, b), m, b)
    return cost


# ------------------------------------------------------------------------------------------------ BC1

@njit(cache=True)
def _bc1_three(E, b):
    c0 = (E[b, 0, 0] << 11) | (E[b, 1, 0] << 5) | E[b, 2, 0]
    c1 = (E[b, 0, 1] << 11) | (E[b, 1, 1] << 5) | E[b, 2, 1]
    return 1 if c0 <= c1 else 0


@njit(cache=True)
def code_bc1(E, I, bw, fi, fd, fdi, update, use_dict, CT, CN, MW, OFF, op, rc, buf):
    """Codes the BC1 blocks (E [n, 3, 2] endpoint values, I [n, 16] indices; filled in when decoding).
    Returns the ideal bits per field (FIELDS_BC1)."""
    n = E.shape[0]
    bh = n // bw
    W = bw * 4
    img = np.zeros((bh * 4, W, 4), np.uint8)
    cost = np.zeros(4)
    widths = np.array([5, 6, 5, 0], np.int64)
    hps = np.zeros(4, np.int64)
    dkeys = np.zeros(DICT_K, np.int64)
    dmodes = np.zeros(DICT_K, np.int64)
    dsrc = np.zeros(DICT_K, np.int64)
    dcnt = 0
    ikeys = np.zeros(DICT_K, np.int64)
    imodes = np.zeros(DICT_K, np.int64)
    isrc = np.zeros(DICT_K, np.int64)
    icnt = 0
    prev_rank = -1
    prev_irank = -1
    pal = np.zeros((4, 4), np.int64)
    chm = np.zeros(4, np.bool_)
    chm[0] = True
    chm[1] = True
    chm[2] = True
    ep8all = np.zeros((n, 4, 6), np.int64)
    err = np.zeros((8 * 8 * 4, NC))
    S8 = np.zeros((3, 4, 2), np.int64)
    SL = np.zeros((3, 4, 2), np.int64)
    ST = np.zeros((3, 4, 2), np.int64)
    Eq = np.zeros((4, 6), np.int64)
    Pb = np.zeros(6, np.int64)
    fq = np.zeros(DICT_K + 1, np.int64)
    pr = np.zeros(4, np.int64)
    cand = np.zeros(NC, np.int64)
    valid = np.zeros(NC, np.bool_)
    cv = np.zeros(NE, np.int64)
    st = np.zeros(NE)
    hs = np.zeros(NE, np.int64)
    decoding = op == OP_DECODE
    for b in range(n):
        bx = b % bw
        by = b // bw
        L = b - 1 if bx > 0 else -1
        T = b - bw if b >= bw else -1
        TL = b - bw - 1 if (bx > 0 and b >= bw) else -1
        hit = False
        dslot = -1
        if use_dict == 1:
            r = -1
            key = np.int64(0)
            if not decoding:
                for c in range(3):
                    for e in range(2):
                        key = key * 64 + E[b, c, e]
                r, dslot = _mtf_find(dkeys, dmodes, dcnt, key, 0)
            sym, c0 = _sym(fd, _rank_bucket(prev_rank), r if r >= 0 else DICT_K, DICT_K + 1, update, op, rc, buf, fq)
            cost[2] += c0
            if decoding and sym < DICT_K:
                r = sym
                dslot = _mtf_slot(dmodes, dcnt, r, 0)
                if dslot < 0:
                    rc[5] = ERR_CORRUPT
                    return cost
            prev_rank = r
            hit = r >= 0
            if hit and decoding:
                s0 = dsrc[dslot]
                for c in range(3):
                    for e in range(2):
                        E[b, c, e] = E[s0, c, e]
        if not hit:
            for c in range(3):
                for e01 in range(2):
                    SL[0, c, e01] = ep8all[L, c, e01] if L >= 0 else 0
                    ST[0, c, e01] = ep8all[T, c, e01] if T >= 0 else 0
                    if L >= 0 and T >= 0:
                        S8[0, c, e01] = _med3(ep8all[L, c, e01], ep8all[T, c, e01], ep8all[TL, c, e01])
                    elif L >= 0:
                        S8[0, c, e01] = ep8all[L, c, e01]
                    elif T >= 0:
                        S8[0, c, e01] = ep8all[T, c, e01]
            ptype = 0 if (L >= 0 and T >= 0) else (1 if (L >= 0 or T >= 0) else 3)
            for c in range(3):
                for e in range(2):
                    Eq[c, e] = 0 if decoding else E[b, c, e]
            V8 = ep8all[b]
            for c in range(3):
                for e in range(2):
                    V8[c, e] = 0 if decoding else _expand8(E[b, c, e], widths[c])
            nbm = (1 if L >= 0 else 0) + (2 if T >= 0 else 0)
            cost[0] += _code_endpoints(0, 1, 3, widths, hps, V8, Eq, S8, ptype != 3, ptype, SL, ST, nbm, err,
                                       CT, CN, MW, update, E[max(L, 0)], L >= 0, E[max(T, 0)], T >= 0, OFF, True, Pb,
                                       cand, valid, cv, st, hs, op, rc, buf)
            if decoding:
                for c in range(3):
                    for e in range(2):
                        E[b, c, e] = Eq[c, e]
        for c in range(3):
            for e in range(2):
                ep8all[b, c, e] = _expand8(E[b, c, e], widths[c])
        if use_dict == 1:
            key = np.int64(0)
            for c in range(3):
                for e in range(2):
                    key = key * 64 + E[b, c, e]
            dcnt = _mtf_front(dkeys, dmodes, dsrc, dcnt, dslot, key, 0, b)
        three = _bc1_three(E, b)
        for c in range(3):
            for e in range(2):
                pal[e, c] = ep8all[b, c, e]
        for c in range(3):
            if three:
                pal[2, c] = (pal[0, c] + pal[1, c]) // 2
                pal[3, c] = 0
            else:
                pal[2, c] = (2 * pal[0, c] + pal[1, c]) // 3
                pal[3, c] = (pal[0, c] + 2 * pal[1, c]) // 3
        ihit = False
        islot = -1
        if use_dict >= 1:
            r = -1
            if not decoding:
                key = np.int64(0)
                for t in range(16):
                    key = key * 4 + I[b, t]
                r, islot = _mtf_find(ikeys, imodes, icnt, key, three)
            sym, c0 = _sym(fdi, _rank_bucket(prev_irank), r if r >= 0 else DICT_K, DICT_K + 1, update, op, rc, buf,
                           fq)
            cost[3] += c0
            if decoding and sym < DICT_K:
                r = sym
                islot = _mtf_slot(imodes, icnt, r, three)
                if islot < 0:
                    rc[5] = ERR_CORRUPT
                    return cost
            prev_irank = r
            ihit = r >= 0
            if ihit and decoding:
                s0 = isrc[islot]
                for t in range(16):
                    I[b, t] = I[s0, t]
        for t in range(16):
            x = bx * 4 + (t % 4)
            y = by * 4 + (t // 4)
            if not ihit:
                pi, conf = _predict_index(img, x, y, pal, 4, chm, pr)
                lv = I[b, t - 1] if t % 4 > 0 else 4
                ctx = ((((three * 2 + (1 if t == 0 else 0)) * 4 + pi) * 3 + conf) * 5) + lv
                v, c0 = _sym(fi, ctx, I[b, t], 4, update, op, rc, buf, fq)
                I[b, t] = v
                cost[1] += c0
            k = I[b, t]
            for c in range(3):
                img[y, x, c] = pal[k, c]
        if use_dict >= 1:
            key = np.int64(0)
            for t in range(16):
                key = key * 4 + I[b, t]
            icnt = _mtf_front(ikeys, imodes, isrc, icnt, islot, key, three, b)
    return cost
