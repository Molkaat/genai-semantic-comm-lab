import math

import numpy as np
import pytest
import torch

from semcomlab import channels as ch
from semcomlab.utils import set_seed


@pytest.fixture(autouse=True)
def _seed():
    set_seed(0)


def rand_qpsk(b=200, k=500):
    s = (torch.randint(0, 2, (b, k)) * 2 - 1) + 1j * (torch.randint(0, 2, (b, k)) * 2 - 1)
    return (s / math.sqrt(2)).to(torch.complex64)


def test_normalize_power_is_unit():
    z = torch.randn(8, 64, dtype=torch.complex64) * 3
    assert torch.allclose(ch.normalize_power(z).abs().pow(2).mean(-1), torch.ones(8), atol=1e-5)


def test_to_complex_roundtrip():
    x = torch.randn(4, 10)
    assert torch.equal(ch.to_real(ch.to_complex(x)), x)


@pytest.mark.parametrize("snr", [0.0, 10.0, 20.0])
def test_awgn_noise_power_matches_snr(snr):
    z = rand_qpsk()
    n = ch.awgn(z, snr) - z
    measured = n.abs().pow(2).mean().item()
    assert measured == pytest.approx(10 ** (-snr / 10), rel=0.05)


def test_awgn_per_row_snr():
    z = rand_qpsk(2, 20000)
    n = ch.awgn(z, torch.tensor([0.0, 20.0])) - z
    p = n.abs().pow(2).mean(-1)
    assert p[0] > 50 * p[1]


def test_rayleigh_gain_has_unit_mean_power():
    z = torch.ones(1, 200000, dtype=torch.complex64)
    y, h = ch.rayleigh(z, 100.0, equalize="none")
    assert h.abs().pow(2).mean().item() == pytest.approx(1.0, rel=0.03)


def test_rayleigh_zf_recovers_at_high_snr():
    z = rand_qpsk(4, 1000)
    y = ch.rayleigh(z, 60.0, equalize="zf")
    assert (y - z).abs().mean().item() < 0.05


def test_rayleigh_block_has_one_fade_per_row():
    z = torch.ones(3, 50, dtype=torch.complex64)
    _, h = ch.rayleigh(z, 30.0, equalize="none", block=True)
    assert h.shape == (3, 1)


def test_rayleigh_mmse_shrinks_in_deep_fade():
    z = rand_qpsk(1, 100000)
    zf = ch.rayleigh(z, 5.0, "zf")
    set_seed(0)
    mm = ch.rayleigh(z, 5.0, "mmse")
    assert (mm - z).abs().pow(2).mean() < (zf - z).abs().pow(2).mean()


def test_rapp_linear_for_small_and_saturating_for_large():
    small = torch.tensor([0.01 + 0j], dtype=torch.complex64)
    big = torch.tensor([10.0 + 0j], dtype=torch.complex64)
    assert ch.rapp_pa(small, 1.0).abs().item() == pytest.approx(0.01, rel=1e-4)
    assert ch.rapp_pa(big, 1.0).abs().item() == pytest.approx(1.0, rel=0.01)


def test_rapp_preserves_phase():
    x = torch.tensor([0.7 + 0.7j], dtype=torch.complex64)
    assert ch.rapp_pa(x, 0.5).angle().item() == pytest.approx(x.angle().item(), abs=1e-6)


def test_ibo_to_asat():
    assert ch.ibo_to_asat(0.0) == pytest.approx(1.0)
    assert ch.ibo_to_asat(6.0) == pytest.approx(1.9953, rel=1e-3)


def test_ofdm_roundtrip_is_identity():
    sym = rand_qpsk(10, 64)
    back = ch.ofdm_demodulate(ch.ofdm_modulate(sym, 4), 64, 4)
    assert torch.allclose(back, sym, atol=1e-5)


def test_ofdm_time_signal_has_unit_power():
    sym = rand_qpsk(200, 64)
    p = ch.ofdm_modulate(sym, 4).abs().pow(2).mean().item()
    assert p == pytest.approx(1.0, rel=0.05)


def test_ofdm_papr_is_high_and_grows_with_subcarriers():
    z64 = rand_qpsk(1, 64 * 400)
    z4 = rand_qpsk(1, 4 * 400)
    p64 = ch.ofdm_papr_db(z64, 64).mean().item()
    p4 = ch.ofdm_papr_db(z4, 4).mean().item()
    assert 7.0 < p64 < 13.0
    assert p64 > p4


def test_pa_distortion_grows_as_ibo_shrinks():
    z = rand_qpsk(100, 64)
    errs = []
    for ibo in [12.0, 6.0, 0.0]:
        y = ch.ofdm_pa_channel(z, 80.0, ibo_db=ibo)
        errs.append((y - z).abs().pow(2).mean().item())
    assert errs[0] < errs[1] < errs[2]


def test_ofdm_without_pa_matches_awgn_noise_level():
    z = rand_qpsk(200, 64)
    y = ch.ofdm_pa_channel(z, 10.0, ibo_db=None)
    assert (y - z).abs().pow(2).mean().item() == pytest.approx(0.1, rel=0.1)


def test_ofdm_handles_non_multiple_lengths():
    z = rand_qpsk(3, 50)
    assert ch.ofdm_pa_channel(z, 20.0, ibo_db=6.0).shape == z.shape


def test_gradients_flow_through_every_channel():
    for kind, kw in [("awgn", {}), ("rayleigh", {"equalize": "mmse"}),
                     ("ofdm_pa", {"ibo_db": 3.0})]:
        z = torch.randn(4, 64, dtype=torch.complex64, requires_grad=True)
        y = ch.make_channel(kind, **kw)(ch.normalize_power(z), 10.0)
        y.abs().sum().backward()
        assert z.grad is not None and torch.isfinite(z.grad).all(), kind
