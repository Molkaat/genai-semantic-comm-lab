# genai-semantic-comm-lab

**Generative AI in Semantic Communications: a practical lab for Master 2 students.**

A set of six CPU-friendly notebooks and a small tested Python package. Students simulate AWGN, Rayleigh and OFDM channels with a Rapp power amplifier,
build a classical separate source and channel coding link, train a learned joint source-channel coding (JSCC) system for images and text,
add hardware impairments and retrain with them in the loop, send compact semantic tokens instead of pixels, and finish with an open challenge.
Every notebook has TODO cells, plots, and discussion questions, and the instructor folder has full solutions with saved outputs.

Built for graduate telecom and AI students bridging signal processing and generative AI.

## Repository structure

```
genai-semantic-comm-lab/
├── README.md                     this file
├── LICENSE                       MIT (code)
├── LICENSE-COURSE-TEXT.md        CC BY 4.0 (course text)
├── CITATION.cff   CONTRIBUTING.md   requirements.txt   pyproject.toml
├── src/semcomlab/                reusable package
│   ├── channels.py               AWGN, Rayleigh, Rapp PA, OFDM, PAPR (differentiable)
│   ├── modulation.py             Gray QAM and Hamming(7,4)
│   ├── codec.py                  toy JPEG-like codec, digital link, bit pipe
│   ├── data.py                   digits images, synthetic text corpus, metrics
│   ├── models.py                 image JSCC, training and evaluation helpers
│   ├── challenge.py              fixed evaluation harness for Part 5
│   └── utils.py                  seeds, environment check, fast mode
├── notebooks/                    STUDENT notebooks (TODO cells, no outputs)
│   ├── nb00_setup_and_channels.ipynb
│   ├── nb01_classical_baseline.ipynb
│   ├── nb02_learned_jscc.ipynb
│   ├── nb03_hardware_realism.ipynb
│   ├── nb04_generative_semantic_tx.ipynb
│   └── nb05_challenge.ipynb
├── instructor/
│   ├── notebooks/                same notebooks, full solutions, saved outputs
│   └── TEACHING_GUIDE.md         session plan with timings, pitfalls, what to listen for
├── docs/
│   ├── REFERENCE_RESULTS.md      numbers measured by running the instructor notebooks
│   ├── reference_results.json    the raw numbers behind that file
│   └── GRADING_RUBRIC.md         challenge rubric (100 points)
├── tests/                        unit tests, notebook sync and hygiene checks
├── tools/                        notebook generator and result tools
└── .github/workflows/ci.yml      unit tests + notebook smoke test
```

## Quick start

**Windows (recommended Python 3.13, same version as CI)**

```powershell
git clone https://github.com/Molkaat/genai-semantic-comm-lab.git
cd genai-semantic-comm-lab
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m pytest -q tests
$env:SEMCOM_FAST = "1"
python -m pytest --nbmake notebooks instructor/notebooks -q
jupyter lab notebooks
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that
PowerShell window, then activate the environment.

**macOS / Linux**

```bash
git clone https://github.com/Molkaat/genai-semantic-comm-lab.git
cd genai-semantic-comm-lab
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python -m pytest -q tests
SEMCOM_FAST=1 python -m pytest --nbmake notebooks instructor/notebooks -q
jupyter lab notebooks
```

The dependency versions in `requirements.txt` are pinned and were tested with Python 3.13. Other Python
versions are not part of the verified setup. The notebook smoke test executes all student and instructor
notebooks with smaller experiments; CI runs the same command.

**Google Colab**

Open a notebook from GitHub in Colab (File, Open notebook, GitHub tab), or use a link of this form:

`https://colab.research.google.com/github/Molkaat/genai-semantic-comm-lab/blob/main/notebooks/nb00_setup_and_channels.ipynb`

The first cell installs the package from GitHub if it is missing. Colab's Python and preinstalled
packages can change, and this route has not been validated; use the Python 3.13 local setup above when
you need the verified, repeatable environment. A GPU is not needed.

**Fast mode.** `SEMCOM_FAST=1` shrinks every experiment so a notebook runs in seconds. CI uses it.

## Learning path

| Part | Notebook | You will | Plan |
|---|---|---|---|
| 0 | `nb00_setup_and_channels` | check the environment, write AWGN, verify BER against theory, implement a Rapp PA, see PAPR | 40 min |
| 1 | `nb01_classical_baseline` | build separate source and channel coding, measure the cliff effect, use link adaptation | 70 min |
| 2 | `nb02_learned_jscc` | train an end-to-end JSCC on AWGN and Rayleigh, compare with Part 1, then a small transformer for text | 110 min |
| 3 | `nb03_hardware_realism` | measure PA damage, retrain with the PA in the loop, trade PAPR against quality | 70 min |
| 4 | `nb04_generative_semantic_tx` | send tokens from a frozen model, reconstruct and answer from them, use a semantic metric | 100 min |
| 5 | `nb05_challenge` | design the best link for OFDM + PA + fading, report honestly | 100 min |

Timings are working time for students. Compute time per notebook is a few minutes at most on a laptop CPU. See `instructor/TEACHING_GUIDE.md`.

## Prerequisites

- Python and basic PyTorch (tensors, `nn.Module`, an optimiser loop).
- Digital communications basics: modulation, SNR, fading, bit error rate.
- No GPU, account, dataset, or pretrained-model downloads are needed. The digits data are bundled with scikit-learn.

## Data and models

- **Images:** the UCI "Optical Recognition of Handwritten Digits" set (8x8, 1797 images), bundled with scikit-learn.
- **Text:** a small synthetic grammar corpus generated on the fly (36 vocabulary entries, including padding and BOS).
- **Models:** small networks trained from scratch in the notebooks. The "pretrained model" of Part 4 is an autoencoder pretrained inside the notebook.

## What was measured, and what was not

Numbers from a real run of the instructor notebooks are in [`docs/REFERENCE_RESULTS.md`](docs/REFERENCE_RESULTS.md) (single seed, 8x8 digits, toy classical codec).
Two full runs gave identical numbers. In that run:

- the classical link shows a cliff, and the learned links degrade gradually;
- the learned link is better at low and medium SNR, while the best classical configuration reaches a higher PSNR at high SNR;
- retraining with the amplifier in the loop helped only when the amplifier was driven hard, and hurt when it was mild;
- the token link was compact but, in this toy setting, was not better than analog JSCC.

**Not tested:** CIFAR-10 loading (`semcomlab.data.load_cifar10`), real pretrained models from a model hub, the Colab install cell,
the GitHub Actions workflow itself, and Python versions other than 3.13. Results do not transfer to real images or real codecs.

## Source repository

This lab is published at <https://github.com/Molkaat/genai-semantic-comm-lab>. The `instructor/` folder
contains complete solutions and is public; use a private repository or branch if you need to assess students
on the TODOs or challenge.

The `instructor/` folder holds full solutions and becomes public with the repository. If you grade the TODOs or the challenge, keep it on a private branch.
After pushing, check that the Actions tab turns green. If the CPU PyTorch install fails there, remove `--extra-index-url` from `.github/workflows/ci.yml`.

## How to cite

See [`CITATION.cff`](CITATION.cff). GitHub shows a "Cite this repository" button once the file is on the default branch.

## License

- Code: MIT, see [`LICENSE`](LICENSE).
- Course text (markdown cells, `docs/`, this README): CC BY 4.0, see [`LICENSE-COURSE-TEXT.md`](LICENSE-COURSE-TEXT.md).

Contributions are welcome, see [`CONTRIBUTING.md`](CONTRIBUTING.md).
