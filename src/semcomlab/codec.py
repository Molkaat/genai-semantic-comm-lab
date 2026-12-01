"""A tiny JPEG-like image codec plus a complete separate source/channel coding link.

The codec: 8x8 DCT -> uniform quantiser -> zigzag -> signed Exp-Golomb code.
It is variable length and has no resynchronisation, so a single flipped bit can
corrupt everything after it. That is exactly why separate coding falls off a cliff.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.fft import dctn, idctn

from .modulation import QAM, hamming74_decode, hamming74_encode

STEPS = np.array([0.02, 0.035, 0.05, 0.075, 0.11, 0.16, 0.24, 0.36])
HEADER_BITS = 3 + 7  # step index (3) + number of coded coefficients (7)


def _zigzag_order(n: int = 8) -> np.ndarray:
    idx = sorted(((i, j) for i in range(n) for j in range(n)),
                 key=lambda p: (p[0] + p[1], p[1] if (p[0] + p[1]) % 2 else p[0]))
    return np.array([i * n + j for i, j in idx])


ZIGZAG = _zigzag_order()


def _eg_encode(v: int) -> list[int]:
    u = 2 * abs(v) - (1 if v > 0 else 0)          # 0,+1,-1,+2,-2 -> 0,1,2,3,4
    s = bin(u + 1)[2:]
    return [0] * (len(s) - 1) + [int(c) for c in s]


def _eg_decode(bits: np.ndarray, pos: int):
    """Return (value, new_pos) or (None, pos) if the stream runs out."""
    z = 0
    while pos + z < len(bits) and bits[pos + z] == 0 and z < 12:
        z += 1
    end = pos + 2 * z + 1
    if end > len(bits):
        return None, pos
    word = bits[pos + z: end]
    u = int("".join(str(int(b)) for b in word), 2) - 1
    v = (u + 1) // 2 * (1 if u % 2 else -1) if u else 0
    return v, end


class ImageCodec:
    """Encode/decode one 8x8 grey image in [0, 1] into a fixed-length bit budget."""

    def __init__(self, budget_bits: int):
        self.budget = budget_bits

    def _quantise(self, img: np.ndarray, step: float) -> np.ndarray:
        c = dctn(img.reshape(8, 8) - 0.5, norm="ortho").reshape(-1)[ZIGZAG]
        return np.round(c / step).astype(int)

    def _pack(self, q: np.ndarray, si: int) -> list[int]:
        nz = np.nonzero(q)[0]
        last = int(nz[-1]) + 1 if len(nz) else 0
        bits = [int(b) for b in f"{si:03b}"] + [int(b) for b in f"{last:07b}"]
        for v in q[:last]:
            bits += _eg_encode(int(v))
        return bits

    def encode(self, img: np.ndarray) -> np.ndarray:
        """Pick the finest quantiser that fits the budget, pad with zeros."""
        best = None
        for si in range(len(STEPS) - 1, -1, -1):          # coarse to fine
            bits = self._pack(self._quantise(img, STEPS[si]), si)
            if len(bits) <= self.budget:
                best = bits
            else:
                break
        if best is None:                                   # even the coarsest does not fit
            best = self._pack(self._quantise(img, STEPS[-1]), len(STEPS) - 1)[: self.budget]
        out = np.zeros(self.budget, dtype=np.int8)
        out[: len(best)] = best
        return out

    def decode(self, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits)
        si = int("".join(str(int(b)) for b in bits[:3]), 2)
        last = min(int("".join(str(int(b)) for b in bits[3:10]), 2), 64)
        q = np.zeros(64)
        pos = HEADER_BITS
        for i in range(last):
            v, pos = _eg_decode(bits, pos)
            if v is None:
                break
            q[i] = v
        c = np.zeros(64)
        c[ZIGZAG] = q * STEPS[si]
        img = idctn(c.reshape(8, 8), norm="ortho") + 0.5
        return np.clip(img, 0, 1).reshape(8, 8)


def digital_link(images: np.ndarray, snr_db: float, channel, k_symbols: int = 32,
                 qam_order: int = 16, code: str = "none", seed: int = 0,
                 _cache: dict | None = None) -> np.ndarray:
    """Send images over a channel with SEPARATE source and channel coding.

    images: (N, 8, 8) in [0, 1]. channel: f(z_complex_tensor (N, k), snr_db) -> same shape.
    The bit budget per image is fixed by k_symbols, the QAM order and the code rate,
    so the digital link and a learned JSCC use exactly the same number of channel uses.
    """
    qam = QAM(qam_order)
    total_bits = k_symbols * qam.bits_per_symbol
    if code == "hamming74":
        payload = (total_bits // 7) * 4
        payload -= payload % 4
    elif code == "none":
        payload = total_bits
    else:
        raise ValueError(code)
    codec = ImageCodec(payload)
    cache = _cache if _cache is not None else {}
    key = (id(images), payload)
    if key not in cache:
        cache[key] = np.stack([codec.encode(im) for im in images])
    tx_bits = cache[key]                                         # (N, payload)
    if code == "hamming74":
        coded = np.stack([hamming74_encode(b) for b in tx_bits])
        pad = total_bits - coded.shape[1]
        coded = np.pad(coded, ((0, 0), (0, pad)))
    else:
        coded = tx_bits
    sym = qam.modulate(coded)                                     # (N, k)
    z = torch.from_numpy(sym.astype(np.complex64))
    with torch.no_grad():
        y = channel(z, snr_db).numpy()
    rx = qam.demodulate(y)                                        # (N, total_bits)
    if code == "hamming74":
        n_coded = (total_bits // 7) * 7
        rx_bits = np.stack([hamming74_decode(r[:n_coded])[:payload] for r in rx])
    else:
        rx_bits = rx
    return np.stack([codec.decode(b) for b in rx_bits])


def bit_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.asarray(a) != np.asarray(b)))


# (modulation order, channel code) pairs the classical link may choose from
DEFAULT_CONFIGS = [(4, "none"), (4, "hamming74"), (16, "none"), (16, "hamming74"),
                   (64, "none"), (64, "hamming74")]


def digital_envelope(images, labels, snrs, channel, k_symbols=32, configs=None):
    """Run every classical (QAM order, code) pair over ``snrs``; return per-config curves
    and the envelope (the best config at each SNR, i.e. ideal link adaptation).

    images: (N, 8, 8); returns dict with arrays 'psnr' and 'acc' shaped (n_cfg, n_snr).
    """
    from .data import judge_classifier, psnr
    configs = configs or DEFAULT_CONFIGS
    judge, cache = judge_classifier(), {}
    P = np.zeros((len(configs), len(snrs)))
    A = np.zeros_like(P)
    for i, (order, code) in enumerate(configs):
        for j, s in enumerate(snrs):
            torch.manual_seed(1000 + j)
            rec = digital_link(images, float(s), channel, k_symbols, order, code, _cache=cache)
            P[i, j] = psnr(images, rec).mean()
            A[i, j] = (judge(rec) == np.asarray(labels)).mean()
    return {"configs": configs, "snr": list(snrs), "psnr": P, "acc": A,
            "psnr_env": P.max(0), "acc_env": A.max(0)}


def bit_pipe(bits: np.ndarray, snr_db: float, channel, qam_order: int = 4, code: str = "none") -> np.ndarray:
    """Send a bit matrix (N, n) over a channel with QAM and an optional Hamming(7,4) code.

    Returns the received bits, same shape. Used for token transmission in Part 4.
    """
    bits = np.asarray(bits, dtype=np.int8)
    n_rows, n = bits.shape
    qam = QAM(qam_order)
    work = bits
    if code == "hamming74":
        pad_in = (-n) % 4
        work = np.stack([hamming74_encode(np.pad(b, (0, pad_in))) for b in bits])
    elif code != "none":
        raise ValueError(code)
    pad = (-work.shape[1]) % qam.bits_per_symbol
    work = np.pad(work, ((0, 0), (0, pad)))
    z = torch.from_numpy(qam.modulate(work).astype(np.complex64))
    with torch.no_grad():
        y = channel(z, snr_db).numpy()
    rx = qam.demodulate(y)
    if code == "hamming74":
        n_coded = (((n + (-n) % 4) // 4) * 7)
        rx = np.stack([hamming74_decode(r[:n_coded]) for r in rx])
    return rx[:, :n]


def channel_uses(n_bits: int, qam_order: int = 4, code: str = "none") -> int:
    """How many complex channel uses ``bit_pipe`` needs for n_bits payload bits."""
    bps = int(np.log2(qam_order))
    if code == "hamming74":
        n_bits = ((n_bits + 3) // 4) * 7
    return int(np.ceil(n_bits / bps))
