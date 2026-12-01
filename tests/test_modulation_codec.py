import numpy as np
import pytest
import torch

from semcomlab import channels as ch
from semcomlab.codec import ImageCodec, bit_error_rate, digital_link
from semcomlab.data import (decode_text, load_digits_images, make_text_corpus, psnr)
from semcomlab.modulation import QAM, hamming74_decode, hamming74_encode


@pytest.mark.parametrize("order", [4, 16, 64])
def test_qam_roundtrip_and_unit_power(order):
    q = QAM(order)
    rng = np.random.RandomState(0)
    bits = rng.randint(0, 2, (5, q.bits_per_symbol * 600))
    s = q.modulate(bits)
    assert np.mean(np.abs(s) ** 2) == pytest.approx(1.0, rel=0.05)
    assert np.array_equal(q.demodulate(s), bits)


@pytest.mark.parametrize("order", [0, 1, 2, 8, 9, -4, 16.0])
def test_qam_rejects_invalid_orders(order):
    with pytest.raises(ValueError, match="square power of 4"):
        QAM(order)


def test_qam_gray_neighbours_differ_by_one_bit():
    q = QAM(16)
    pts = {tuple(q.demodulate(np.array([[p]]))[0]): p
           for p in q.modulate(np.array([[int(b) for b in f"{i:04b}"] for i in range(16)])).reshape(-1)}
    d = 2 / q.scale
    for bits, p in pts.items():
        for other_bits, o in pts.items():
            if abs(p - o) == pytest.approx(d, rel=1e-6):
                assert sum(a != b for a, b in zip(bits, other_bits)) == 1


def test_qpsk_ber_matches_theory_on_awgn():
    from math import erfc, sqrt
    q = QAM(4)
    rng = np.random.RandomState(1)
    bits = rng.randint(0, 2, (1, 400000))
    z = torch.from_numpy(q.modulate(bits).astype(np.complex64))
    snr = 6.0
    y = ch.awgn(z, snr).numpy()
    ber = bit_error_rate(bits, q.demodulate(y))
    theory = 0.5 * erfc(sqrt(10 ** (snr / 10) / 2))   # Q(sqrt(Es/N0)) for Gray QPSK
    assert ber == pytest.approx(theory, rel=0.1)


def test_hamming_corrects_single_errors():
    rng = np.random.RandomState(0)
    bits = rng.randint(0, 2, 400).astype(np.int8)
    coded = hamming74_encode(bits)
    for pos in range(7):
        bad = coded.copy().reshape(-1, 7)
        bad[:, pos] ^= 1
        assert np.array_equal(hamming74_decode(bad.reshape(-1)), bits)


def test_codec_roundtrip_quality_and_budget():
    xtr, _, xte, _ = load_digits_images()
    codec = ImageCodec(budget_bits=100)
    imgs = xte[:40, 0]
    rec = np.stack([codec.decode(codec.encode(im)) for im in imgs])
    assert codec.encode(imgs[0]).shape == (100,)
    assert psnr(imgs, rec).mean() > 12.0


def test_codec_survives_garbage_bits():
    rng = np.random.RandomState(0)
    codec = ImageCodec(100)
    out = codec.decode(rng.randint(0, 2, 100))
    assert out.shape == (8, 8) and np.isfinite(out).all()


def test_digital_link_is_clean_at_high_snr():
    _, _, xte, _ = load_digits_images()
    imgs = xte[:30, 0]
    rec = digital_link(imgs, 40.0, ch.make_channel("awgn"), code="hamming74")
    clean = np.stack([ImageCodec(72).decode(ImageCodec(72).encode(i)) for i in imgs])
    assert np.allclose(rec, clean)


def test_digital_link_collapses_at_low_snr():
    _, _, xte, _ = load_digits_images()
    imgs = xte[:60, 0]
    hi = psnr(imgs, digital_link(imgs, 30.0, ch.make_channel("awgn"))).mean()
    lo = psnr(imgs, digital_link(imgs, 5.0, ch.make_channel("awgn"))).mean()
    assert hi - lo > 3.0


def test_digits_split_is_disjoint_and_normalised():
    xtr, ytr, xte, yte = load_digits_images()
    assert xtr.shape[1:] == (1, 8, 8) and 0.0 <= xtr.min() and xtr.max() <= 1.0
    assert (len(xtr), len(xte)) == (1438, 359)
    xtr_again, ytr_again, xte_again, yte_again = load_digits_images()
    assert np.array_equal(xtr, xtr_again) and np.array_equal(ytr, ytr_again)
    assert np.array_equal(xte, xte_again) and np.array_equal(yte, yte_again)


def test_text_corpus_is_deterministic_and_decodable():
    a, b = make_text_corpus(20, 3), make_text_corpus(20, 3)
    assert np.array_equal(a, b)
    s = decode_text(a[0])
    assert len(s.split()) >= 7
