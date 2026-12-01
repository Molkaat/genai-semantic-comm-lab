# Teaching guide

Audience: international Master 2 students in telecom and AI, who know basic PyTorch, modulation, SNR and fading.
Language: English. Hardware: a laptop CPU or free Colab is enough.

**Assumed format.** The course brief left the number and length of sessions open. This guide assumes
**4 sessions of 3 hours**. Section "Other formats" shows how to compress it.

## Compute time per notebook

Measured on a 2-core cloud CPU with the default settings (instructor notebooks, one run).
Student machines may be slower, so keep the margin. With `SEMCOM_FAST=1` every notebook runs in well under a minute.

| Notebook | Measured run time | Student working time (plan) |
|---|---|---|
| 0 Setup and channels | about 6 s | 40 to 45 min |
| 1 Classical baseline | about 16 s | 70 to 75 min |
| 2 Learned JSCC (images and text) | about 95 s | 110 to 120 min |
| 3 Hardware realism | about 65 s | 70 to 75 min |
| 4 Generative extension | about 22 s | 100 to 110 min |
| 5 Challenge | about 31 s | 100 to 110 min |

## Session plan (4 x 3 h)

| Session | Block | Min |
|---|---|---|
| 1 | Welcome, setup check (`env_check`), goals of the course | 15 |
| | Notebook 0: AWGN, Rayleigh, PAPR and the PA | 45 |
| | Notebook 1: classical link and the cliff | 75 |
| | Discussion questions of notebooks 0 and 1 | 25 |
| | Buffer | 20 |
| 2 | Notebook 2, images: training loop, comparison with the classical link | 70 |
| | Notebook 2, text: transformer JSCC | 50 |
| | Discussion | 25 |
| | Buffer | 35 |
| 3 | Notebook 3: PA, retraining, PAPR trade-off | 75 |
| | Notebook 4, first half: tokenizer, bit conversion, token link | 70 |
| | Discussion | 20 |
| | Buffer | 15 |
| 4 | Notebook 4, second half: pictures, channels, noise-aware decoder | 30 |
| | Notebook 5: challenge | 110 |
| | Short results round and wrap-up | 25 |
| | Buffer | 15 |

## Other formats

- **3 sessions of 3 h:** skip the text half of notebook 2 and the noise-aware decoder in notebook 4 (mark them optional), and give notebook 5 as homework.
- **2 sessions of 4 h:** session 1 = notebooks 0 to 2 (images only), session 2 = notebooks 3 and 4. Challenge as homework.
- **Self study:** follow the numbers 0 to 5. Each notebook is independent of the previous one except for ideas.

## How the repository is organised for you

- `notebooks/` has the student versions. Every TODO has a placeholder that runs, so a student who is stuck still gets plots, and `check(...)` cells print `PASS` or `TODO not done yet` instead of crashing.
- `instructor/notebooks/` has the same notebooks with full solutions and real saved outputs.
- Both are generated from `tools/nb/*.py`. Edit there, never in the `.ipynb` files.
- **Solutions are public if you publish this repository as is.** If you grade the TODOs or the challenge, keep the `instructor/` folder out of the public branch (for example keep it on a private branch or a private repository).

## Where students usually get stuck

| Place | Symptom | What to say |
|---|---|---|
| Notebook 0, TODO 1 | Noise power off by a factor of 2 | A complex Gaussian with variance N0 has real and imaginary parts of variance N0/2 each. |
| Notebook 0, TODO 2 | Q function confusion | Use `erfc`. `Q(u) = 0.5 * erfc(u / sqrt(2))`. |
| Notebook 1, TODO 1 | BER always 0 or 0.5 | Check that the same bits are used for the comparison and that SNR is in dB. |
| Notebook 2, TODO 1 | Loss does not move | `opt.zero_grad()`, `loss.backward()`, `opt.step()` in that order, and the SNR must be a tensor with one value per example. |
| Notebook 2, TODO 3 | Shape errors | `h.flatten(1)` has shape (B, 11*d). `to_complex` pairs the last dimension, so it needs an even size. |
| Notebook 3 | "Negative IBO" feels wrong | IBO = saturation level minus average power. Negative means the average power is above saturation. The amplifier is deep in compression. |
| Notebook 4, TODO 1 | Wrong token shape | Compare `chunks[:, :, None, :]` with `cbk[None]`. Sum over the last axis, argmin over the codebook axis. |

## Discussion questions: what to listen for

Notebook 0
1. Deep fades: when |h| is tiny the receiver divides by a tiny number and amplifies noise. Errors come in bursts. The average BER is dominated by rare deep fades, hence the 1/SNR slope.
2. OFDM is popular for equalisation and flexible resource use. Lower PAPR costs efficiency elsewhere: clipping, tone reservation, precoding, or fewer subcarriers.
3. Outer points of the constellation have the largest amplitudes, so they are compressed most.

Notebook 1
1. Hamming(7,4) corrects one error per block. When errors are common, a block often has two or more, and decoding makes things worse.
2. Variable-length source code without resynchronisation, plus a hard-decision separate channel code. Learned JSCC avoids the bit stream altogether.
3. A better codec would raise the plateau and it would not remove the cliff, because the cliff comes from bit-error sensitivity.

Notebook 2
1. Without normalisation the encoder can scale its output up, which raises the effective SNR for free.
2. In the shipped run, the model trained only at 20 dB was better at high SNR and worse at low SNR. A real receiver meets SNRs it was not trained for when the user moves or interference changes.
3. A single wrong token can change meaning. Pixel errors are mostly graceful. Choose the metric first (token accuracy, semantic similarity), then the loss.

Notebook 3
1. Dense constellations need small errors, so they are fragile. The learned link spreads information over many symbols and is less sensitive to clipping of a few peaks.
2. In the shipped run, the model trained for IBO = -3 dB was worse than the AWGN-trained one when the PA was mild. Hardware-aware training is worth it when the hardware really runs near saturation. Possible fixes: train over a range of IBOs, or condition the network on the operating point.
3. This is a battery versus quality trade-off. A plot like the one in the notebook is a tool for choosing the operating point.

Notebook 4
1. Clean but wrong output is silent. Noisy output is visible. For safety-critical use, silent errors are usually worse, so you want error detection.
2. The receiver can estimate SNR from pilots and pick the decoder, or the system can add error detection and fall back.
3. Assign index bits so that neighbours in the embedding space differ in few bits (Gray-like labelling of an ordered codebook), or train the codebook jointly with the channel.

Notebook 5
Ask students for a table of every variant and a second seed for the best one. Reward honesty about failed ideas.

## Honest limits you should know

- The default image data are 8x8 digits, chosen because they run on any CPU in seconds and need no download. Real images are harder.
- The text corpus is synthetic (a tiny grammar). It teaches the mechanics, not language modelling.
- In notebook 4 the frozen "pretrained" model is an autoencoder trained inside the notebook. Using a real pretrained model from a model hub is a good extension and was **not** tested here.
- CIFAR-10 loading exists (`semcomlab.data.load_cifar10`) and was **not** tested, because the authoring environment could not reach the dataset host.
- All results are single runs with seed 0.
