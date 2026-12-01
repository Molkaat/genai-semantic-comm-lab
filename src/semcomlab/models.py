"""A small image JSCC model and the packaged training / evaluation helpers.

Notebook 2 asks you to write the training loop yourself first. Later notebooks
use ``train_jscc`` (the same loop, packaged) so they stay short.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import channels as ch
from .data import judge_classifier, psnr
from .utils import set_seed


class ImageJSCC(nn.Module):
    """Image (B, 64) -> k complex symbols -> channel -> image (B, 64).

    Input -> Encoder -> power normalisation -> Channel -> Decoder -> Output
    """

    def __init__(self, k: int = 32, hidden: int = 128, n_pix: int = 64):
        super().__init__()
        self.k = k
        self.enc = nn.Sequential(nn.Linear(n_pix, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2 * k))
        self.dec = nn.Sequential(nn.Linear(2 * k, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_pix), nn.Sigmoid())

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return ch.normalize_power(ch.to_complex(self.enc(x)))

    def decode(self, y: torch.Tensor) -> torch.Tensor:
        return self.dec(ch.to_real(y))

    def forward(self, x, snr_db, channel):
        return self.decode(channel(self.encode(x), snr_db))


def train_jscc(model, x_train, channel, snr_range=(0.0, 20.0), epochs=100, lr=2e-3,
               batch=64, seed=0, aux_loss=None, verbose=False):
    """Train end to end with a random SNR per example. Returns the loss history.

    aux_loss: optional f(z_tx_complex) -> scalar added to the MSE (for example a PAPR penalty).
    """
    set_seed(seed)
    x_train = torch.as_tensor(x_train).reshape(len(x_train), -1)
    opt = torch.optim.Adam(model.parameters(), lr)
    hist = []
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(x_train))
        tot = 0.0
        for i in range(0, len(x_train), batch):
            xb = x_train[perm[i:i + batch]]
            snr = torch.empty(len(xb)).uniform_(*snr_range)
            z = model.encode(xb)
            xhat = model.decode(channel(z, snr))
            loss = ((xhat - xb) ** 2).mean()
            if aux_loss is not None:
                loss = loss + aux_loss(z)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        hist.append(tot / len(x_train))
        if verbose and (ep % 20 == 0 or ep == epochs - 1):
            print(f"epoch {ep:3d}  loss {hist[-1]:.5f}")
    model.eval()
    return hist


@torch.no_grad()
def evaluate_jscc(model, x_test, y_test, channel, snrs, seed=123):
    """Mean PSNR (dB) and judge-classifier accuracy of the reconstructions at each SNR."""
    model.eval()
    x = torch.as_tensor(x_test).reshape(len(x_test), -1)
    judge = judge_classifier()
    out = {"snr": list(snrs), "psnr": [], "acc": []}
    for s in snrs:
        set_seed(seed)
        r = model(x, float(s), channel).numpy()
        out["psnr"].append(float(psnr(x.numpy(), r).mean()))
        out["acc"].append(float((judge(r) == np.asarray(y_test)).mean()))
    return out


def papr_penalty(weight: float = 0.01, n_sub: int = 64, oversample: int = 4):
    """aux_loss that pushes the OFDM peak-to-average power ratio down (used in Part 3 / challenge)."""
    def f(z):
        return weight * ch.ofdm_papr_db(z, n_sub, oversample).mean()
    return f
