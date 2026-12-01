"""Small public datasets that need no download.

* Images: the UCI "Optical Recognition of Handwritten Digits" set (1797 images, 8x8),
  bundled with scikit-learn. Optional CIFAR-10 via torchvision (needs internet).
* Text: a tiny synthetic grammar corpus generated on the fly (no external data).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# ------------------------------------------------------------------ images


def load_digits_images(seed: int = 0, test_fraction: float = 0.2):
    """Return (x_train, y_train, x_test, y_test); x has shape (N, 1, 8, 8), values in [0, 1]."""
    from sklearn.datasets import load_digits
    d = load_digits()
    x = (d.images / 16.0).astype(np.float32)[:, None]
    y = d.target.astype(np.int64)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(x))
    n_test = int(len(x) * test_fraction)
    te, tr = perm[:n_test], perm[n_test:]
    return x[tr], y[tr], x[te], y[te]


def load_cifar10(root: str = "./data", n_train: int = 5000, n_test: int = 1000):
    """OPTIONAL. Needs torchvision and internet. Not used by the notebooks by default."""
    from torchvision import datasets  # imported lazily on purpose
    tr = datasets.CIFAR10(root, train=True, download=True)
    te = datasets.CIFAR10(root, train=False, download=True)
    f = lambda d, n: (np.asarray(d.data[:n], dtype=np.float32).transpose(0, 3, 1, 2) / 255.0,
                      np.asarray(d.targets[:n], dtype=np.int64))
    return (*f(tr, n_train), *f(te, n_test))


@lru_cache(maxsize=4)
def judge_classifier(seed: int = 0):
    """A frozen digit classifier used as a 'semantic judge' on reconstructed images.

    Returns a function mapping images (N, 8, 8) or (N, 1, 8, 8) in [0, 1] to labels.
    """
    from sklearn.linear_model import LogisticRegression
    xtr, ytr, _, _ = load_digits_images(seed)
    clf = LogisticRegression(max_iter=2000).fit(xtr.reshape(len(xtr), -1), ytr)
    return lambda imgs: clf.predict(np.asarray(imgs).reshape(len(imgs), -1))


def psnr(x: np.ndarray, xhat: np.ndarray) -> np.ndarray:
    """Per-image PSNR in dB for images in [0, 1]. Higher is better."""
    mse = np.mean((np.asarray(x) - np.asarray(xhat)) ** 2, axis=tuple(range(1, np.ndim(x))))
    return 10 * np.log10(1.0 / np.maximum(mse, 1e-10))


# ------------------------------------------------------------------ text

_DET = ["the", "a", "one", "every"]
_ADJ = ["red", "small", "old", "quiet", "fast", "bright", "green", "tired"]
_NOUN = ["cat", "dog", "robot", "student", "river", "engineer", "signal", "antenna", "bird", "teacher"]
_VERB = ["sees", "follows", "hears", "finds", "likes", "tracks", "calls", "helps"]
_PREP = ["near", "behind", "under", "beside"]
_SPECIAL = ["<pad>", "<bos>"]
VOCAB = _SPECIAL + _DET + _ADJ + _NOUN + _VERB + _PREP
STOI = {w: i for i, w in enumerate(VOCAB)}
SEQ_LEN = 11


def make_text_corpus(n: int, seed: int = 0) -> np.ndarray:
    """Sentences like 'the red cat sees a small dog near the river', as token ids (n, SEQ_LEN)."""
    rng = np.random.RandomState(seed)
    out = np.zeros((n, SEQ_LEN), dtype=np.int64)
    for i in range(n):
        w = [rng.choice(_DET), rng.choice(_ADJ), rng.choice(_NOUN), rng.choice(_VERB),
             rng.choice(_DET), rng.choice(_ADJ), rng.choice(_NOUN)]
        if rng.rand() < 0.5:
            w += [rng.choice(_PREP), rng.choice(_DET), rng.choice(_NOUN)]
        ids = [STOI[t] for t in w]
        out[i, : len(ids)] = ids
    return out


def decode_text(ids) -> str:
    return " ".join(VOCAB[i] for i in ids if VOCAB[i] != "<pad>")
