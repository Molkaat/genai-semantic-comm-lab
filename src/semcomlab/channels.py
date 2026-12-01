"""Differentiable channel models.

All functions take complex64 torch tensors, return complex64 tensors, and let
gradients flow, so you can put them inside a training loop.

Conventions
-----------
* Transmit symbols have average power 1 (use ``normalize_power``).
* SNR is Es/N0 in dB, measured at the power amplifier INPUT, per in-band symbol.
* Rayleigh channels give the receiver perfect channel knowledge (CSI).
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- helpers


def normalize_power(z: torch.Tensor) -> torch.Tensor:
    """Scale each row so its average symbol power is exactly 1."""
    p = z.abs().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return z / p.sqrt()


def to_complex(x: torch.Tensor) -> torch.Tensor:
    """Pair up the last dimension of a real tensor: (..., 2k) -> complex (..., k)."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.complex(a, b)


def to_real(z: torch.Tensor) -> torch.Tensor:
    """Inverse of ``to_complex``: complex (..., k) -> real (..., 2k)."""
    return torch.stack([z.real, z.imag], dim=-1).flatten(-2)


def noise_var(snr_db) -> torch.Tensor:
    """Complex noise variance N0 for unit-power symbols: N0 = 10^(-SNR/10)."""
    return 10 ** (-torch.as_tensor(snr_db, dtype=torch.float32) / 10)


def _cn(shape, var, device=None) -> torch.Tensor:
    """Circular complex Gaussian noise with variance ``var`` (broadcastable)."""
    std = (var / 2).sqrt()
    return torch.complex(torch.randn(shape, device=device), torch.randn(shape, device=device)) * std


def _prep_snr(snr_db, z: torch.Tensor) -> torch.Tensor:
    """Allow a scalar SNR or one SNR per batch row; return N0 shaped for broadcasting."""
    n0 = noise_var(snr_db).to(z.device)
    if n0.ndim == 1:
        n0 = n0.view(-1, *([1] * (z.ndim - 1)))
    return n0


# ---------------------------------------------------------------- AWGN / Rayleigh


def awgn(z: torch.Tensor, snr_db) -> torch.Tensor:
    """y = x + n,  n ~ CN(0, N0)."""
    return z + _cn(z.shape, _prep_snr(snr_db, z), z.device)


def rayleigh(z: torch.Tensor, snr_db, equalize: str = "zf", block: bool = False):
    """Flat Rayleigh fading with perfect CSI at the receiver.

    y = h x + n, with h ~ CN(0, 1). Fast fading (one h per symbol) by default;
    ``block=True`` uses one h per row (a whole image or sentence sees the same fade).

    equalize: "zf" returns y/h (zero forcing), "mmse" returns conj(h) y / (|h|^2 + N0),
    "none" returns y and h so the caller can handle CSI itself.
    """
    n0 = _prep_snr(snr_db, z)
    hshape = (*z.shape[:-1], 1) if block else z.shape
    h = _cn(hshape, torch.tensor(1.0), z.device)
    y = h * z + _cn(z.shape, n0, z.device)
    if equalize == "zf":
        return y / h
    if equalize == "mmse":
        return h.conj() * y / (h.abs().pow(2) + n0)
    if equalize == "none":
        return y, h
    raise ValueError(f"unknown equalize mode: {equalize}")


# ---------------------------------------------------------------- power amplifier


def rapp_pa(x: torch.Tensor, a_sat: float, p: float = 2.0) -> torch.Tensor:
    """Rapp solid-state power amplifier (amplitude distortion only, no AM/PM).

    y = x / (1 + (|x|/A_sat)^(2p))^(1/(2p)).  Small signals pass unchanged,
    large signals are squeezed toward A_sat. Larger p means a sharper knee.
    """
    r = x.abs().clamp_min(1e-12)
    return x / (1 + (r / a_sat).pow(2 * p)).pow(1 / (2 * p))


def ibo_to_asat(ibo_db: float) -> float:
    """Input back-off IBO = 10 log10(A_sat^2 / P_avg). With P_avg = 1, A_sat = 10^(IBO/20)."""
    return 10 ** (ibo_db / 20)


def papr_db(x: torch.Tensor) -> torch.Tensor:
    """Peak-to-average power ratio in dB, per row (last dimension is time)."""
    p = x.abs().pow(2)
    return 10 * torch.log10(p.amax(dim=-1) / p.mean(dim=-1).clamp_min(1e-12))


# ---------------------------------------------------------------- OFDM


def ofdm_modulate(sym: torch.Tensor, oversample: int = 4) -> torch.Tensor:
    """Frequency symbols (M, N) -> time samples (M, L*N) with unit average power.

    The N subcarriers sit at the band edges of an L*N point IFFT, so the signal is
    oversampled by L (needed to see the true peaks that the PA reacts to).
    """
    m, n = sym.shape
    big = torch.zeros(m, oversample * n, dtype=sym.dtype, device=sym.device)
    big[:, : n // 2] = sym[:, : n // 2]
    big[:, -(n - n // 2):] = sym[:, n // 2:]
    return torch.fft.ifft(big, dim=-1, norm="ortho") * math.sqrt(oversample)


def ofdm_demodulate(t: torch.Tensor, n: int, oversample: int = 4) -> torch.Tensor:
    """Time samples (M, L*N) -> frequency symbols (M, N). Out-of-band content is dropped."""
    big = torch.fft.fft(t / math.sqrt(oversample), dim=-1, norm="ortho")
    return torch.cat([big[:, : n // 2], big[:, -(n - n // 2):]], dim=-1)


def ofdm_pa_channel(
    z: torch.Tensor,
    snr_db,
    ibo_db: float | None = 6.0,
    n_sub: int = 64,
    oversample: int = 4,
    p: float = 2.0,
    fading: str = "none",
) -> torch.Tensor:
    """OFDM -> Rapp PA -> (optional flat Rayleigh) -> AWGN -> OFDM demod.

    z: complex (B, k) symbols. They are streamed through OFDM symbols of ``n_sub``
    subcarriers (zero padded at the end). ``ibo_db=None`` disables the PA.
    fading: "none" or "rayleigh" (one fade per OFDM symbol, ZF equalised).
    """
    b, k = z.shape
    flat = z.reshape(-1)
    pad = (-flat.numel()) % n_sub
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype, device=flat.device)])
    sym = flat.view(-1, n_sub)
    t = ofdm_modulate(sym, oversample)
    if ibo_db is not None:
        t = rapp_pa(t, ibo_to_asat(ibo_db), p)
    n0 = noise_var(snr_db)
    if n0.ndim > 0:  # per-row SNR is not meaningful once rows are mixed in OFDM symbols
        n0 = n0.mean()
    n0 = n0.to(z.device)
    if fading == "rayleigh":
        h = _cn((t.shape[0], 1), torch.tensor(1.0), z.device)
        t = h * t
    t = t + _cn(t.shape, n0 * oversample, z.device)  # noise per sample so in-band N0 is correct
    rx = ofdm_demodulate(t, n_sub, oversample)
    if fading == "rayleigh":
        rx = rx / h
    out = rx.reshape(-1)[: b * k].view(b, k)
    return out


def ofdm_papr_db(z: torch.Tensor, n_sub: int = 64, oversample: int = 4) -> torch.Tensor:
    """PAPR (dB) of every OFDM symbol produced from the stream ``z`` (B, k)."""
    flat = z.reshape(-1)
    pad = (-flat.numel()) % n_sub
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=flat.dtype, device=flat.device)])
    return papr_db(ofdm_modulate(flat.view(-1, n_sub), oversample))


# ---------------------------------------------------------------- factory


def make_channel(kind: str, **kw):
    """Return ``f(z, snr_db) -> y`` for kind in {"awgn", "rayleigh", "ofdm_pa"}."""
    if kind == "awgn":
        return lambda z, snr: awgn(z, snr)
    if kind == "rayleigh":
        return lambda z, snr: rayleigh(z, snr, **kw)
    if kind == "ofdm_pa":
        return lambda z, snr: ofdm_pa_channel(z, snr, **kw)
    raise ValueError(f"unknown channel kind: {kind}")
