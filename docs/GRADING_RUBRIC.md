# Challenge grading rubric (Notebook 5)

Total: **100 points.** The challenge channel is OFDM + Rapp PA (IBO = -3 dB) + Rayleigh fading, with k = 32 complex channel uses per image.
The score is the mean PSNR over SNR 0, 5, 10, 15, 20 dB on the fixed held-out split (`semcomlab.challenge.score`).

| Criterion | Points | What earns full marks |
|---|---|---|
| **1. Valid and reproducible** | 20 | Notebook runs top to bottom without errors. `score(...)["valid"]` is `True` (k = 32, at most 200,000 parameters). Seeds are fixed. No training on the held-out split. Training time is about 5 minutes or less on CPU. |
| **2. Performance** | 25 | See the thresholds below. |
| **3. Ablation and honesty** | 25 | A table lists every variant tried, including failures, with the score of each. At least one change is tested alone. The best design is re-run with a second seed and the spread is reported. |
| **4. Hardware insight** | 15 | The report explains the result using PAPR, IBO, or compression of the PA, with evidence from the student's own plots (for example PAPR before and after). |
| **5. Communication** | 15 | One clear page, labelled plots, claims that match the numbers, limits stated. |

## Performance thresholds (criterion 2)

Relative to the baseline JSCC trained on AWGN only (the notebook prints it).

| Gain in mean PSNR over the baseline | Points |
|---|---|
| less than +0.10 dB | 0 to 5 |
| +0.10 dB or more | 10 |
| +0.40 dB or more | 18 |
| +0.75 dB or more | 25 |

**Calibration.** The thresholds were set from one reference run (see `docs/REFERENCE_RESULTS.md`, Part 5): the baseline
and the instructor solution differ by the amount listed there. Seed-to-seed spread is a few tenths of a dB, so
re-calibrate on your own machine before grading, and award the top band only when the student also shows a second seed.

## Penalties

- Training on the held-out split: criterion 1 and 2 score 0.
- Claims that the numbers do not support: up to -10 in criterion 5.
- Copying code from another group without credit: handle under your university rules.
