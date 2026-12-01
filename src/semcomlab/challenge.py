"""Fixed evaluation harness for the final challenge (Notebook 5).

Channel: OFDM (64 subcarriers, 4x oversampling) -> Rapp PA at IBO = -3 dB
         -> flat Rayleigh fading per OFDM symbol (perfect CSI) -> AWGN.
Budget : k = 32 complex channel uses per 8x8 image.
Score  : mean PSNR (dB) over SNR in {0, 5, 10, 15, 20} on the fixed held-out test split.
"""
from __future__ import annotations

import numpy as np
import torch

from . import channels as ch
from .data import load_digits_images
from .models import evaluate_jscc

SNRS = (0, 5, 10, 15, 20)
IBO_DB = -3.0
K = 32
MAX_PARAMS = 200_000


def challenge_channel():
    return ch.make_channel("ofdm_pa", ibo_db=IBO_DB, fading="rayleigh")


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def score(model) -> dict:
    """Return mean PSNR, mean judge accuracy, mean transmit PAPR and parameter count."""
    _, _, xte, yte = load_digits_images()
    r = evaluate_jscc(model, xte, yte, challenge_channel(), SNRS)
    with torch.no_grad():
        z = model.encode(torch.as_tensor(xte).flatten(1))
        papr = float(ch.ofdm_papr_db(z).mean())
    out = {"psnr_per_snr": [round(p, 2) for p in r["psnr"]],
           "mean_psnr": round(float(np.mean(r["psnr"])), 3),
           "mean_acc": round(float(np.mean(r["acc"])), 3),
           "mean_papr_db": round(papr, 2),
           "params": n_params(model)}
    out["valid"] = out["params"] <= MAX_PARAMS and z.shape[-1] == K
    return out
