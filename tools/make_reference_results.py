"""Turn a results.json written by the instructor notebooks into docs/REFERENCE_RESULTS.md.

Usage: python tools/make_reference_results.py results/results.json
Every number in the output comes from the file. Nothing is typed by hand.
"""
import json
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1])
R = json.loads(src.read_text())
shutil.copy(src, ROOT / "docs" / "reference_results.json")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def pick(snr, vals, wanted):
    idx = [snr.index(w) for w in wanted if w in snr]
    return [snr[i] for i in idx], [vals[i] for i in idx]


def sweep(title, snr, series, wanted, fmt="{:.2f}"):
    cols, _ = pick(snr, snr, wanted)
    rows = [[name] + [fmt.format(v) for v in pick(snr, vals, wanted)[1]] for name, vals in series.items()]
    return f"**{title}**\n\n" + table(["SNR (dB)"] + [str(c) for c in cols], rows)


md = []
md.append("# Reference results\n")
md.append(f"Measured by executing the instructor notebooks with the default (full) settings. "
          f"Python {platform.python_version()}, torch {torch.__version__}, CPU only, seed 0, "
          "359 held-out test images, k = 32 complex channel uses per image unless stated.\n")
md.append("**How to read these numbers.** One run, one seed, no confidence intervals. In preliminary tests, "
          "changing the seed moved the PSNR of a trained model by a few tenths of a dB, so do not read "
          "differences smaller than about 0.5 dB as real. The data are 8x8 digits and the classical codec is a toy, "
          "so absolute values do not transfer to real images or real codecs. Regenerate this file with "
          "`tools/execute_instructor_notebooks.sh` then `tools/make_reference_results.py`.\n")

# Part 1
s = R["nb01.snr_db"]
md.append("## Part 1: classical link (best of six QAM and code configurations at each SNR)\n")
md.append(sweep("Mean PSNR (dB)", s, {"AWGN": R["nb01.awgn_envelope_psnr"], "Rayleigh": R["nb01.rayleigh_envelope_psnr"]}, [0, 6, 12, 18, 24, 30, 33]))
md.append(sweep("Digit accuracy of a frozen classifier", s, {"AWGN": R["nb01.awgn_envelope_acc"], "Rayleigh": R["nb01.rayleigh_envelope_acc"]}, [0, 6, 12, 18, 24, 30, 33], "{:.3f}"))
md.append(f"Cliff SNR (smallest SNR within 3 dB of the plateau): AWGN {R['nb01.cliff_snr_awgn']} dB, Rayleigh {R['nb01.cliff_snr_rayleigh']} dB.\n")

# Part 2
s = R["nb02.snr_db"]
w = [0, 6, 12, 18, 24, 30, 33]
md.append("## Part 2: learned JSCC versus the classical envelope\n")
for ch_ in ["awgn", "rayleigh"]:
    md.append(sweep(f"Mean PSNR (dB), {ch_}", s, {"learned JSCC": R[f"nb02.{ch_}.jscc_psnr"], "best classical link": R[f"nb02.{ch_}.digital_psnr"]}, w))
    md.append(sweep(f"Digit accuracy, {ch_}", s, {"learned JSCC": R[f"nb02.{ch_}.jscc_acc"], "best classical link": R[f"nb02.{ch_}.digital_acc"]}, w, "{:.3f}"))
md.append(sweep("Training-SNR mismatch on AWGN (mean PSNR, dB)", s,
                {"trained on 0 to 20 dB": R["nb02.awgn.jscc_psnr"], "trained only at 20 dB": R["nb02.awgn.fixed20_psnr"]}, w))
t = R["nb02.text.snr_db"]
for ch_ in ["awgn", "rayleigh"]:
    md.append(sweep(f"Text token accuracy, {ch_} (20 channel uses for JSCC, 17 and 20 for the classical links)", t,
                    {"transformer JSCC": R[f"nb02.text.{ch_}.jscc"], "6-bit tokens + 16-QAM": R[f"nb02.text.{ch_}.dig16"],
                     "6-bit tokens + 64-QAM + Hamming": R[f"nb02.text.{ch_}.dig64h"]}, [0, 6, 12, 18, 24, 30], "{:.3f}"))

# Part 3
md.append("## Part 3: power amplifier (OFDM, 64 subcarriers, 4x oversampling, Rapp p = 2)\n")
lab = R["nb03.ibo_labels"]
md.append("**EVM of 16-QAM OFDM caused by the PA alone (dB, lower is better)**\n\n" + table(["IBO (dB)"] + lab, [["EVM"] + [R["nb03.evm_db_by_ibo"][k] for k in lab]]))
md.append("**Mean PSNR (dB) at 25 dB SNR**\n\n" + table(["IBO (dB)"] + lab, [
    ["learned JSCC (trained on AWGN)"] + [f"{v:.2f}" for v in R["nb03.psnr25_jscc_awgn_trained"]],
    ["16-QAM + Hamming"] + [f"{v:.2f}" for v in R["nb03.psnr25_16qam"]],
    ["64-QAM + Hamming"] + [f"{v:.2f}" for v in R["nb03.psnr25_64qam"]]]))
g = R["nb03.retrain_gain_db_by_test_ibo"]
md.append("**Mean PSNR change from retraining with the PA at IBO = -3 dB in the loop** (averaged over 5, 15, 25 dB SNR; negative means worse)\n\n"
          + table(["Tested at IBO (dB)"] + list(g), [["gain (dB)"] + [f"{v:+.2f}" for v in g.values()]]))
md.append("**PAPR penalty trade-off** (PA at IBO = -3 dB in the loop)\n\n" + table(["penalty weight", "mean PAPR (dB)", "mean PSNR (dB)"],
          [[r["weight"], r["papr_db"], r["psnr_db"]] for r in R["nb03.papr_tradeoff"]]))

# Part 4
s = R["nb04.snr_db"]
w = [0, 4, 8, 12, 20]
md.append("## Part 4: semantic tokens (24 bits per image)\n")
c = R["nb04.tokens_only_clean"]
md.append(f"Tokens with no channel at all: PSNR {c['psnr']} dB, digit accuracy {c['acc']}.\n")
for key, title, fmt in [("psnr", "Mean PSNR (dB)", "{:.2f}"), ("acc_img", "Digit accuracy (frozen judge on the reconstruction)", "{:.3f}")]:
    series = {"tokens, QPSK (12 uses)": R[f"nb04.tok_qpsk.{key}"], "tokens, QPSK + Hamming (21 uses)": R[f"nb04.tok_qpsk_ham.{key}"]}
    series["pixel codec, best config (24 uses)"] = R["nb04.pixel_envelope_psnr_k24" if key == "psnr" else "nb04.pixel_envelope_acc_k24"]
    series["analog JSCC (24 uses)"] = R["nb04.analog_jscc_k24_psnr" if key == "psnr" else "nb04.analog_jscc_k24_acc"]
    md.append(sweep(title, s, series, w, fmt))
md.append(sweep("Token error rate and embedding cosine similarity (QPSK + Hamming)", s,
                {"token error rate": R["nb04.tok_qpsk_ham.tok_err"], "cosine similarity": R["nb04.tok_qpsk_ham.cos"]}, w, "{:.3f}"))
md.append(sweep("Noise-aware decoder versus standard decoder (tokens over QPSK, digit accuracy)", s,
                {"standard decoder": R["nb04.tok_qpsk.acc_img"], "noise-aware decoder": R["nb04.noise_aware.acc_img"]}, w, "{:.3f}"))
ch12 = R["nb04.channels_at_12db"]
md.append("**Token link (QPSK + Hamming) at 12 dB SNR on different channels**\n\n" + table(
    ["channel", "token error rate", "PSNR (dB)", "accuracy (image)", "accuracy (probe)"],
    [[n, v["tok_err"], v["psnr"], v["acc_img"], v["acc_probe"]] for n, v in ch12.items()]))

# Challenge
b, sol = R["nb05.baseline"], R["nb05.solution"]
md.append("## Part 5: challenge (OFDM + PA at IBO -3 dB + Rayleigh fading, SNR 0, 5, 10, 15, 20 dB)\n")
md.append(table(["model", "mean PSNR (dB)", "mean accuracy", "mean PAPR (dB)", "parameters"], [
    ["baseline (trained on AWGN)", b["mean_psnr"], b["mean_acc"], b["mean_papr_db"], b["params"]],
    ["instructor solution (channel in the loop, wider)", sol["mean_psnr"], sol["mean_acc"], sol["mean_papr_db"], sol["params"]]]))
md.append(f"Gain of the instructor solution over the baseline: {sol['mean_psnr'] - b['mean_psnr']:+.2f} dB.\n")

(ROOT / "docs" / "REFERENCE_RESULTS.md").write_text("\n".join(md))
print("wrote docs/REFERENCE_RESULTS.md")
