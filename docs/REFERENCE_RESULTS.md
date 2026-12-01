# Reference results

Measured by executing the instructor notebooks with the default (full) settings. Python 3.13.18, torch 2.15.0+cu132, CPU only, seed 0, 359 held-out test images, k = 32 complex channel uses per image unless stated.

**How to read these numbers.** One run, one seed, no confidence intervals. In preliminary tests, changing the seed moved the PSNR of a trained model by a few tenths of a dB, so do not read differences smaller than about 0.5 dB as real. The data are 8x8 digits and the classical codec is a toy, so absolute values do not transfer to real images or real codecs. Regenerate this file with `tools/execute_instructor_notebooks.sh` then `tools/make_reference_results.py`.

## Part 1: classical link (best of six QAM and code configurations at each SNR)

**Mean PSNR (dB)**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| AWGN | 7.27 | 11.62 | 13.68 | 20.08 | 24.27 | 24.47 | 24.47 |
| Rayleigh | 6.74 | 8.92 | 11.38 | 12.50 | 16.13 | 18.98 | 20.64 |

**Digit accuracy of a frozen classifier**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| AWGN | 0.123 | 0.426 | 0.721 | 0.942 | 0.950 | 0.955 | 0.955 |
| Rayleigh | 0.117 | 0.156 | 0.384 | 0.596 | 0.763 | 0.883 | 0.922 |

Cliff SNR (smallest SNR within 3 dB of the plateau): AWGN 24.0 dB, Rayleigh 27.0 dB.

## Part 2: learned JSCC versus the classical envelope

**Mean PSNR (dB), awgn**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| learned JSCC | 18.24 | 20.94 | 22.00 | 22.31 | 22.39 | 22.41 | 22.41 |
| best classical link | 7.27 | 11.62 | 13.68 | 20.08 | 24.27 | 24.47 | 24.47 |

**Digit accuracy, awgn**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| learned JSCC | 0.908 | 0.953 | 0.955 | 0.961 | 0.961 | 0.961 | 0.961 |
| best classical link | 0.123 | 0.426 | 0.721 | 0.942 | 0.950 | 0.955 | 0.955 |

**Mean PSNR (dB), rayleigh**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| learned JSCC | 15.09 | 17.88 | 19.46 | 20.10 | 20.30 | 20.37 | 20.39 |
| best classical link | 6.74 | 8.92 | 11.38 | 12.50 | 16.13 | 18.98 | 20.64 |

**Digit accuracy, rayleigh**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| learned JSCC | 0.755 | 0.891 | 0.939 | 0.961 | 0.964 | 0.961 | 0.961 |
| best classical link | 0.117 | 0.156 | 0.384 | 0.596 | 0.763 | 0.883 | 0.922 |

**Training-SNR mismatch on AWGN (mean PSNR, dB)**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 | 33 |
|---|---|---|---|---|---|---|---|
| trained on 0 to 20 dB | 18.24 | 20.94 | 22.00 | 22.31 | 22.39 | 22.41 | 22.41 |
| trained only at 20 dB | 16.64 | 20.31 | 22.41 | 23.21 | 23.46 | 23.53 | 23.54 |

**Text token accuracy, awgn (20 channel uses for JSCC, 17 and 20 for the classical links)**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 |
|---|---|---|---|---|---|---|
| transformer JSCC | 0.758 | 0.980 | 1.000 | 1.000 | 1.000 | 1.000 |
| 6-bit tokens + 16-QAM | 0.152 | 0.392 | 0.845 | 1.000 | 1.000 | 1.000 |
| 6-bit tokens + 64-QAM + Hamming | 0.115 | 0.303 | 0.730 | 0.985 | 1.000 | 1.000 |

**Text token accuracy, rayleigh (20 channel uses for JSCC, 17 and 20 for the classical links)**

| SNR (dB) | 0 | 6 | 12 | 18 | 24 | 30 |
|---|---|---|---|---|---|---|
| transformer JSCC | 0.460 | 0.742 | 0.934 | 0.987 | 0.996 | 0.997 |
| 6-bit tokens + 16-QAM | 0.132 | 0.312 | 0.618 | 0.865 | 0.961 | 0.989 |
| 6-bit tokens + 64-QAM + Hamming | 0.096 | 0.233 | 0.527 | 0.831 | 0.961 | 0.992 |

## Part 3: power amplifier (OFDM, 64 subcarriers, 4x oversampling, Rapp p = 2)

**EVM of 16-QAM OFDM caused by the PA alone (dB, lower is better)**

| IBO (dB) | no PA | 9 | 6 | 3 | 0 | -3 | -6 |
|---|---|---|---|---|---|---|---|
| EVM | -100.0 | -30.9 | -21.9 | -15.1 | -10.2 | -6.8 | -4.6 |

**Mean PSNR (dB) at 25 dB SNR**

| IBO (dB) | no PA | 9 | 6 | 3 | 0 | -3 | -6 |
|---|---|---|---|---|---|---|---|
| learned JSCC (trained on AWGN) | 22.44 | 22.43 | 22.36 | 22.01 | 21.02 | 19.32 | 17.37 |
| 16-QAM + Hamming | 14.44 | 14.44 | 14.44 | 14.34 | 9.31 | 7.03 | 7.21 |
| 64-QAM + Hamming | 18.10 | 18.10 | 17.83 | 12.28 | 6.46 | 6.36 | 6.84 |

**Mean PSNR change from retraining with the PA at IBO = -3 dB in the loop** (averaged over 5, 15, 25 dB SNR; negative means worse)

| Tested at IBO (dB) | 3 | 0 | -3 | -6 |
|---|---|---|---|---|
| gain (dB) | -1.60 | -0.31 | +1.20 | +2.02 |

**PAPR penalty trade-off** (PA at IBO = -3 dB in the loop)

| penalty weight | mean PAPR (dB) | mean PSNR (dB) |
|---|---|---|
| 0.0 | 6.68 | 19.62 |
| 0.001 | 6.06 | 19.2 |
| 0.003 | 4.53 | 17.48 |
| 0.01 | 3.2 | 11.94 |

## Part 4: semantic tokens (24 bits per image)

Tokens with no channel at all: PSNR 18.23 dB, digit accuracy 0.936.

**Mean PSNR (dB)**

| SNR (dB) | 0 | 4 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| tokens, QPSK (12 uses) | 10.59 | 13.91 | 17.41 | 18.19 | 18.23 |
| tokens, QPSK + Hamming (21 uses) | 12.01 | 16.49 | 18.23 | 18.23 | 18.23 |
| pixel codec, best config (24 uses) | 7.38 | 8.35 | 12.08 | 12.60 | 16.89 |
| analog JSCC (24 uses) | 17.52 | 19.71 | 21.04 | 21.71 | 22.11 |

**Digit accuracy (frozen judge on the reconstruction)**

| SNR (dB) | 0 | 4 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| tokens, QPSK (12 uses) | 0.326 | 0.616 | 0.883 | 0.933 | 0.936 |
| tokens, QPSK + Hamming (21 uses) | 0.454 | 0.805 | 0.936 | 0.936 | 0.936 |
| pixel codec, best config (24 uses) | 0.125 | 0.189 | 0.396 | 0.485 | 0.875 |
| analog JSCC (24 uses) | 0.841 | 0.922 | 0.942 | 0.955 | 0.955 |

**Token error rate and embedding cosine similarity (QPSK + Hamming)**

| SNR (dB) | 0 | 4 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| token error rate | 0.455 | 0.088 | 0.000 | 0.000 | 0.000 |
| cosine similarity | 0.659 | 0.896 | 0.959 | 0.959 | 0.959 |

**Noise-aware decoder versus standard decoder (tokens over QPSK, digit accuracy)**

| SNR (dB) | 0 | 4 | 8 | 12 | 20 |
|---|---|---|---|---|---|
| standard decoder | 0.326 | 0.616 | 0.883 | 0.933 | 0.936 |
| noise-aware decoder | 0.354 | 0.660 | 0.886 | 0.925 | 0.925 |

**Token link (QPSK + Hamming) at 12 dB SNR on different channels**

| channel | token error rate | PSNR (dB) | accuracy (image) | accuracy (probe) |
|---|---|---|---|---|
| AWGN | 0.0 | 18.23 | 0.936 | 0.908 |
| Rayleigh | 0.058 | 17.268 | 0.886 | 0.861 |
| OFDM+PA IBO 3 dB | 0.0 | 18.23 | 0.936 | 0.908 |
| OFDM+PA IBO -3 dB | 0.024 | 17.803 | 0.905 | 0.889 |

## Part 5: challenge (OFDM + PA at IBO -3 dB + Rayleigh fading, SNR 0, 5, 10, 15, 20 dB)

| model | mean PSNR (dB) | mean accuracy | mean PAPR (dB) | parameters |
|---|---|---|---|---|
| baseline (trained on AWGN) | 17.264 | 0.84 | 7.62 | 66176 |
| instructor solution (channel in the loop, wider) | 18.04 | 0.856 | 6.48 | 197760 |

Gain of the instructor solution over the baseline: +0.78 dB.
