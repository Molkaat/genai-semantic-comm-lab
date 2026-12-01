import numpy as np
import torch

from semcomlab import channels as ch
from semcomlab.codec import digital_envelope
from semcomlab.data import load_digits_images
from semcomlab.models import ImageJSCC, evaluate_jscc, papr_penalty, train_jscc
from semcomlab.utils import set_seed


def test_jscc_training_reduces_loss_and_symbols_have_unit_power():
    set_seed(0)
    xtr, _, xte, yte = load_digits_images()
    m = ImageJSCC(k=16)
    hist = train_jscc(m, xtr, ch.make_channel("awgn"), epochs=6)
    assert hist[-1] < hist[0]
    z = m.encode(torch.tensor(xte[:10]).flatten(1))
    assert torch.allclose(z.abs().pow(2).mean(-1), torch.ones(10), atol=1e-4)


def test_jscc_degrades_gracefully_with_snr():
    set_seed(0)
    xtr, _, xte, yte = load_digits_images()
    chan = ch.make_channel("awgn")
    m = ImageJSCC(k=32)
    train_jscc(m, xtr, chan, epochs=25)
    r = evaluate_jscc(m, xte, yte, chan, [0, 10, 20])
    assert r["psnr"][2] > r["psnr"][0] > 12.0
    assert r["psnr"][2] - r["psnr"][0] < 8.0


def test_papr_penalty_is_differentiable():
    z = torch.randn(8, 32, dtype=torch.complex64, requires_grad=True)
    papr_penalty(0.1)(ch.normalize_power(z)).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_digital_envelope_shapes_and_envelope_is_max():
    _, _, xte, yte = load_digits_images()
    out = digital_envelope(xte[:20, 0], yte[:20], [10, 30], ch.make_channel("awgn"))
    assert out["psnr"].shape == (6, 2)
    assert np.allclose(out["psnr_env"], out["psnr"].max(0))
