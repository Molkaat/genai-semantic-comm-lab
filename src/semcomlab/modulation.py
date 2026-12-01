"""Gray-coded square QAM and a (7,4) Hamming code, in plain numpy."""
from __future__ import annotations

import numpy as np


def _gray(n: np.ndarray) -> np.ndarray:
    return n ^ (n >> 1)


def _levels(m_side: int) -> np.ndarray:
    return np.arange(-(m_side - 1), m_side, 2, dtype=float)


class QAM:
    """Square M-QAM (M = 4, 16, 64) with Gray labelling and unit average power."""

    def __init__(self, order: int = 16):
        if not isinstance(order, (int, np.integer)) or order < 4:
            raise ValueError("order must be a square power of 4 (4, 16, 64, ...)")
        k = int(np.log2(order))
        side = int(np.sqrt(order))
        if side * side != order or k % 2:
            raise ValueError("order must be a square power of 4 (4, 16, 64, ...)")
        self.order, self.bits_per_symbol, self.side = order, k, side
        half = k // 2
        lev = _levels(side)
        # level index i (0..side-1) carries Gray code of i
        self._gray_of_idx = _gray(np.arange(side))
        self._idx_of_gray = np.argsort(self._gray_of_idx)
        self.scale = np.sqrt(2 * (order - 1) / 3)
        self._lev = lev
        self._half = half

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """bits (..., n) with n multiple of bits_per_symbol -> complex symbols (..., n/bps)."""
        bits = np.asarray(bits, dtype=np.int64)
        b = bits.reshape(*bits.shape[:-1], -1, self.bits_per_symbol)
        w = 1 << np.arange(self._half - 1, -1, -1)
        gi = (b[..., : self._half] * w).sum(-1)
        gq = (b[..., self._half:] * w).sum(-1)
        i = self._lev[self._idx_of_gray[gi]]
        q = self._lev[self._idx_of_gray[gq]]
        return (i + 1j * q) / self.scale

    def demodulate(self, sym: np.ndarray) -> np.ndarray:
        """Hard decision. complex symbols (..., m) -> bits (..., m * bps)."""
        s = np.asarray(sym) * self.scale
        def axis(v):
            idx = np.clip(np.round((v + (self.side - 1)) / 2), 0, self.side - 1).astype(int)
            g = self._gray_of_idx[idx]
            return ((g[..., None] >> np.arange(self._half - 1, -1, -1)) & 1)
        bi, bq = axis(s.real), axis(s.imag)
        return np.concatenate([bi, bq], axis=-1).reshape(*s.shape[:-1], -1).astype(np.int8)


# ---- Hamming (7,4): corrects any single bit error per 7-bit block

_G = np.array([[1, 0, 0, 0, 1, 1, 0],
               [0, 1, 0, 0, 1, 0, 1],
               [0, 0, 1, 0, 0, 1, 1],
               [0, 0, 0, 1, 1, 1, 1]], dtype=np.int64)
_H = np.array([[1, 1, 0, 1, 1, 0, 0],
               [1, 0, 1, 1, 0, 1, 0],
               [0, 1, 1, 1, 0, 0, 1]], dtype=np.int64)


def hamming74_encode(bits: np.ndarray) -> np.ndarray:
    """bits (n,) with n multiple of 4 -> coded bits (7n/4,)."""
    b = np.asarray(bits, dtype=np.int64).reshape(-1, 4)
    return ((b @ _G) % 2).reshape(-1).astype(np.int8)


def hamming74_decode(coded: np.ndarray) -> np.ndarray:
    """Hard-decision single-error-correcting decoder. coded (7m,) -> bits (4m,)."""
    c = np.asarray(coded, dtype=np.int64).reshape(-1, 7).copy()
    syn = (c @ _H.T) % 2                      # (m, 3)
    # the syndrome equals the column of H at the error position
    cols = _H.T                               # (7, 3)
    for pos in range(7):
        hit = (syn == cols[pos]).all(axis=1) & syn.any(axis=1)
        c[hit, pos] ^= 1
    return c[:, :4].reshape(-1).astype(np.int8)
