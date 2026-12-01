from build_notebooks import code, md, todo

TITLE = "Part 1: Classical baseline and the cliff effect"
MINUTES = 40
OBJECTIVES = [
    "Build a classical link with separate source coding and channel coding.",
    "Measure BER and image quality versus SNR and locate the cliff.",
    "Understand why link adaptation (switching QAM order and code) only softens the cliff.",
]

CELLS = [
    md("""
    ## The separate-coding pipeline

    ```
    Image -> Source coder (DCT + entropy code) -> Channel coder (Hamming 7,4) -> QAM
          -> Channel -> QAM demod -> Channel decoder -> Source decoder -> Image
    ```

    The source coder removes redundancy. The channel coder adds it back in a controlled way.
    The two blocks never talk to each other. Each blocks assumes the other one did its job.

    Our data are the 8x8 handwritten digits from the public UCI "Optical Recognition of
    Handwritten Digits" set (bundled with scikit-learn, no download). Our source coder is a small
    JPEG-like codec: DCT, quantiser, zigzag scan, Exp-Golomb code. It is a toy on purpose, so
    you can read all of it in `src/semcomlab/codec.py`.

    **Fair comparison rule used in this whole course:** every scheme gets the same number of
    complex channel uses per image, k = 32.
    """),
    code("""
    from semcomlab.data import load_digits_images, psnr, judge_classifier
    from semcomlab.codec import ImageCodec, digital_link, digital_envelope
    from semcomlab.modulation import QAM

    xtr, ytr, xte, yte = load_digits_images()
    n_test = scale(360, 100)
    imgs, labels = xte[:n_test, 0], yte[:n_test]
    print("test images:", imgs.shape, " pixel range:", imgs.min(), imgs.max())

    # Rate versus distortion of the source coder alone (no channel)
    budgets = [24, 36, 48, 72, 96, 128, 192]
    rd = []
    for B in budgets:
        c = ImageCodec(B)
        rec = np.stack([c.decode(c.encode(im)) for im in imgs])
        rd.append(psnr(imgs, rec).mean())
    plt.figure(figsize=(6, 4)); plt.plot(budgets, rd, "o-")
    plt.xlabel("Bit budget per image"); plt.ylabel("PSNR (dB)")
    plt.title("Source coder only: more bits, better image"); plt.show()
    """),
    md("""
    ## 1. BER versus SNR for different QAM orders

    **TODO 1.** Fill in `ber_vs_snr`: draw random bits, modulate with `QAM(order)`, send them through
    `channel(z, snr)`, demodulate, and return the fraction of wrong bits for each SNR.
    """),
    todo(
        student="""
        def ber_vs_snr(order, snrs, channel, n_symbols=20000):
            qam = QAM(order)
            out = []
            for s in snrs:
                # TODO: bits = random 0/1 array of shape (1, n_symbols * bits_per_symbol)
                #       z = torch.from_numpy(qam.modulate(bits).astype(np.complex64))
                #       y = channel(z, s) ; rx = qam.demodulate(y.numpy())
                #       append the mean of (rx != bits)
                out.append(0.0)    # placeholder
            return np.array(out)
        """,
        solution="""
        def ber_vs_snr(order, snrs, channel, n_symbols=20000):
            qam = QAM(order)
            rng = np.random.RandomState(0)
            out = []
            for s in snrs:
                bits = rng.randint(0, 2, (1, n_symbols * qam.bits_per_symbol))
                z = torch.from_numpy(qam.modulate(bits).astype(np.complex64))
                rx = qam.demodulate(channel(z, s).numpy())
                out.append(np.mean(rx != bits))
            return np.array(out)
        """,
    ),
    code("""
    awgn = ch.make_channel("awgn")
    rayl = ch.make_channel("rayleigh", equalize="zf")
    snrs = np.arange(0, 34, 3) if not FAST else np.arange(0, 34, 6)
    n_sym = scale(20000, 4000)

    plt.figure(figsize=(6.5, 4))
    for order, mk in [(4, "o"), (16, "s"), (64, "^")]:
        b = np.maximum(ber_vs_snr(order, snrs, awgn, n_sym), 1e-6)
        plt.semilogy(snrs, b, mk + "-", label=f"{order}-QAM")
    plt.ylim(1e-5, 1); plt.xlabel("SNR Es/N0 (dB)"); plt.ylabel("Bit error rate")
    plt.title("AWGN: denser constellations need more SNR"); plt.legend(); plt.show()
    check("BER of 4-QAM at 0 dB is between 5% and 20%",
          0.05 < ber_vs_snr(4, [0], awgn, 20000)[0] < 0.2)
    """),
    md("""
    ## 2. From bit errors to broken images

    Our variable-length code has no resynchronisation. One wrong bit early in the stream shifts every
    later code word. So image quality does not shrink slowly with BER. It collapses.

    **TODO 2.** Fill in `psnr_vs_snr` to run `digital_link` for each SNR and return the mean PSNR.
    Call: `digital_link(imgs, snr, channel, k_symbols=32, qam_order=order, code=code)`.
    """),
    todo(
        student="""
        def psnr_vs_snr(order, code, snrs, channel):
            out = []
            for s in snrs:
                # TODO: rec = digital_link(...); out.append(mean PSNR of (imgs, rec))
                out.append(0.0)    # placeholder
            return np.array(out)
        """,
        solution="""
        def psnr_vs_snr(order, code, snrs, channel):
            out = []
            for j, s in enumerate(snrs):
                torch.manual_seed(1000 + j)
                rec = digital_link(imgs, float(s), channel, 32, order, code)
                out.append(psnr(imgs, rec).mean())
            return np.array(out)
        """,
    ),
    code("""
    plt.figure(figsize=(6.5, 4))
    for order, code_, mk in [(16, "none", "o"), (16, "hamming74", "s"), (64, "hamming74", "^")]:
        plt.plot(snrs, psnr_vs_snr(order, code_, snrs, awgn), mk + "-", label=f"{order}-QAM, code={code_}")
    plt.xlabel("SNR Es/N0 (dB)"); plt.ylabel("Mean PSNR (dB)")
    plt.title("Separate coding on AWGN: a cliff, then a plateau"); plt.legend(); plt.show()

    # What the cliff looks like
    show_snrs = [2, 6, 10, 14, 20, 30]
    fig, axs = plt.subplots(3, len(show_snrs) + 1, figsize=(12, 5.5))
    for r, idx in enumerate([0, 1, 2]):
        axs[r, 0].imshow(imgs[idx], cmap="gray", vmin=0, vmax=1); axs[r, 0].set_title("original" if r == 0 else "")
        for c, s in enumerate(show_snrs, 1):
            torch.manual_seed(7)
            rec = digital_link(imgs[:3], float(s), awgn, 32, 16, "hamming74")
            axs[r, c].imshow(rec[idx], cmap="gray", vmin=0, vmax=1)
            if r == 0: axs[r, c].set_title(f"{s} dB")
    for a in axs.flat: a.axis("off")
    plt.suptitle("16-QAM + Hamming(7,4): received image at different SNR"); plt.tight_layout(); plt.show()
    """),
    md("""
    ## 3. Link adaptation: pick the best (QAM order, code) at each SNR

    A real system switches modulation and coding as the channel changes. The best choice at each
    SNR is called the **envelope**. It is the strongest classical baseline in this lab, because it
    assumes the transmitter always knows the SNR.
    """),
    code("""
    env_a = digital_envelope(imgs, labels, snrs, awgn)
    env_r = digital_envelope(imgs, labels, snrs, rayl)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax, env, name in zip(axs, [env_a, env_r], ["AWGN", "Rayleigh (fast fading, ZF)"]):
        for cfg, p in zip(env["configs"], env["psnr"]):
            ax.plot(snrs, p, lw=1, alpha=0.6, label=f"{cfg[0]}-QAM {cfg[1]}")
        ax.plot(snrs, env["psnr_env"], "k-", lw=3, label="envelope (best config)")
        ax.set_xlabel("SNR Es/N0 (dB)"); ax.set_ylabel("Mean PSNR (dB)"); ax.set_title(name)
    axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()

    log_result("nb01.snr_db", [int(s) for s in snrs])
    log_result("nb01.awgn_envelope_psnr", env_a["psnr_env"].round(2).tolist())
    log_result("nb01.rayleigh_envelope_psnr", env_r["psnr_env"].round(2).tolist())
    log_result("nb01.awgn_envelope_acc", env_a["acc_env"].round(3).tolist())
    log_result("nb01.rayleigh_envelope_acc", env_r["acc_env"].round(3).tolist())
    """),
    md("""
    **TODO 3.** Define the *cliff SNR*: the smallest SNR where the envelope PSNR is within `drop_db`
    of its plateau (the maximum over all SNRs). A smaller cliff SNR is better. Return `np.nan` if it never gets there.
    """),
    todo(
        student="""
        def cliff_snr(snrs, psnr_curve, drop_db=3.0):
            # TODO: plateau = max of the curve; return the first snr whose psnr >= plateau - drop_db
            return np.nan   # placeholder
        """,
        solution="""
        def cliff_snr(snrs, psnr_curve, drop_db=3.0):
            plateau = np.max(psnr_curve)
            ok = np.where(np.asarray(psnr_curve) >= plateau - drop_db)[0]
            return float(np.asarray(snrs)[ok[0]]) if len(ok) else np.nan
        """,
    ),
    code("""
    ca, cr = cliff_snr(snrs, env_a["psnr_env"]), cliff_snr(snrs, env_r["psnr_env"])
    print(f"cliff SNR (within 3 dB of plateau): AWGN {ca} dB, Rayleigh {cr} dB")
    print(f"plateau PSNR: AWGN {env_a['psnr_env'].max():.1f} dB, Rayleigh {env_r['psnr_env'].max():.1f} dB")
    log_result("nb01.cliff_snr_awgn", ca); log_result("nb01.cliff_snr_rayleigh", cr)
    check("cliff SNR is a number", not np.isnan(ca))
    check("Rayleigh cliff is at a higher SNR than AWGN", (not np.isnan(ca)) and cr > ca)
    """),
]

QUESTIONS = [
    "Why does the Hamming code help at medium SNR but not at low SNR? What happens to its single-error guarantee when bit errors are common?",
    "The envelope still falls off a cliff. Which design choice (separate coding, fixed-length blocks, hard decisions) is responsible, and what would you change?",
    "Our codec is a toy. Name one thing a real codec (JPEG, HEVC) would do better and say whether that would move the cliff or only raise the plateau.",
]
