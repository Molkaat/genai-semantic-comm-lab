from build_notebooks import code, md, todo

TITLE = "Part 3: Hardware realism (power amplifier and PAPR)"
MINUTES = 45
OBJECTIVES = [
    "Measure how a nonlinear power amplifier degrades classical and learned links.",
    "Retrain with the impairment inside the training loop and measure what it recovers.",
    "Explore the trade-off between PAPR and reconstruction quality.",
]

CELLS = [
    md("""
    ## What changes

    ```
    Input -> Encoder -> Power norm -> OFDM -> Rapp PA -> AWGN -> OFDM demod -> Decoder -> Output
    ```

    The PA squashes large amplitudes. Images with big peaks lose more. The channel module is
    still differentiable, so gradients flow through the PA. That is what lets us train **with
    the impairment in the loop**.

    Remember: IBO is how far the average power sits below saturation. Positive IBO is
    mild clipping. **Negative IBO means the amplifier is driven into hard compression.**
    """),
    code("""
    from semcomlab.data import load_digits_images, psnr
    from semcomlab.models import ImageJSCC, train_jscc, evaluate_jscc, papr_penalty
    from semcomlab.codec import digital_link
    from semcomlab.modulation import QAM

    xtr, ytr, xte, yte = load_digits_images()
    n_test = scale(360, 100)
    xte, yte = xte[:n_test], yte[:n_test]
    EPOCHS = scale(100, 8)
    awgn = ch.make_channel("awgn")
    pa = lambda ibo, **kw: ch.make_channel("ofdm_pa", ibo_db=ibo, **kw)

    set_seed(SEED)
    m_awgn = ImageJSCC(k=32)
    train_jscc(m_awgn, xtr, awgn, epochs=EPOCHS)
    with torch.no_grad():
        z = m_awgn.encode(torch.tensor(xte).flatten(1))
    gauss = (torch.randn(2000, 32) + 1j * torch.randn(2000, 32)).to(torch.complex64) / 2 ** 0.5
    print(f"mean OFDM PAPR of the JSCC symbols: {ch.ofdm_papr_db(z).mean():.2f} dB")
    print(f"mean OFDM PAPR of random Gaussian symbols: {ch.ofdm_papr_db(gauss).mean():.2f} dB")
    """),
    md("""
    **TODO 1.** Error vector magnitude (EVM) tells you how far the received constellation is from the
    transmitted one:

    $$\\mathrm{EVM_{dB}} = 10\\log_{10}\\frac{\\mathbb{E}|y - x|^2}{\\mathbb{E}|x|^2}$$

    In plain English: the distortion power compared to the signal power, in dB. More negative is better.
    Write `evm_db(x, y)`.
    """),
    todo(
        student="""
        def evm_db(x, y):
            # TODO: return the EVM in dB as a Python float
            return 0.0   # placeholder
        """,
        solution="""
        def evm_db(x, y):
            return float(10 * torch.log10((y - x).abs().pow(2).mean() / x.abs().pow(2).mean()))
        """,
    ),
    code("""
    q16 = QAM(16)
    bits = np.random.RandomState(0).randint(0, 2, (1, 4 * 64 * scale(200, 40)))
    zq = torch.from_numpy(q16.modulate(bits).astype(np.complex64))
    ibos = [None, 9, 6, 3, 0, -3, -6]
    evm = []
    for ibo in ibos:
        set_seed(1)
        evm.append(evm_db(zq, ch.ofdm_pa_channel(zq, 100.0, ibo_db=ibo)))   # SNR 100 dB: only the PA distorts
    labels = ["no PA" if i is None else str(i) for i in ibos]
    plt.figure(figsize=(6.5, 4)); plt.plot(range(len(ibos)), evm, "o-")
    plt.xticks(range(len(ibos)), labels); plt.xlabel("IBO (dB)"); plt.ylabel("EVM (dB), lower is better")
    plt.title("Distortion added by the PA alone (16-QAM OFDM)"); plt.show()
    check("EVM gets worse as IBO decreases", evm[-1] > evm[1] > -200)
    log_result("nb03.evm_db_by_ibo", dict(zip(labels, np.round(evm, 1).tolist())))
    """),
    md("""
    ## 1. How badly does each link suffer?

    We sweep IBO at a fixed SNR of 25 dB for: the AWGN-trained JSCC, and 16-QAM and 64-QAM classical links
    (Hamming coded, same 32 channel uses).

    **TODO 2.** Fill in the loop: for each IBO, evaluate `m_awgn` through `pa(ibo)` and record mean PSNR.
    Use `evaluate_jscc(model, xte, yte, channel, [snr])["psnr"][0]`.
    """),
    todo(
        student="""
        psnr_jscc_awgn_trained = []
        for ibo in ibos:
            # TODO: evaluate m_awgn through pa(ibo) at 25 dB and append the PSNR
            psnr_jscc_awgn_trained.append(0.0)   # placeholder
        """,
        solution="""
        psnr_jscc_awgn_trained = []
        for ibo in ibos:
            psnr_jscc_awgn_trained.append(evaluate_jscc(m_awgn, xte, yte, pa(ibo), [25])["psnr"][0])
        """,
    ),
    code("""
    dig = {}
    for order in [16, 64]:
        dig[order] = []
        for ibo in ibos:
            torch.manual_seed(3)
            rec = digital_link(xte[:, 0], 25.0, pa(ibo), 32, order, "hamming74")
            dig[order].append(psnr(xte[:, 0], rec).mean())

    plt.figure(figsize=(7, 4.2))
    plt.plot(range(len(ibos)), psnr_jscc_awgn_trained, "o-", label="learned JSCC (trained on AWGN)")
    plt.plot(range(len(ibos)), dig[16], "s--", label="16-QAM + Hamming")
    plt.plot(range(len(ibos)), dig[64], "^--", label="64-QAM + Hamming")
    plt.xticks(range(len(ibos)), labels); plt.xlabel("IBO (dB)"); plt.ylabel("Mean PSNR (dB) at 25 dB SNR")
    plt.title("Effect of the power amplifier"); plt.legend(); plt.show()
    log_result("nb03.ibo_labels", labels)
    log_result("nb03.psnr25_jscc_awgn_trained", np.round(psnr_jscc_awgn_trained, 2).tolist())
    log_result("nb03.psnr25_16qam", np.round(dig[16], 2).tolist())
    log_result("nb03.psnr25_64qam", np.round(dig[64], 2).tolist())
    """),
    md("""
    ## 2. Retrain with the PA in the loop

    The decoder and encoder now see the clipped signal during training, so they can adapt:
    for example by learning symbols whose peaks matter less.

    **TODO 3.** Train a new `ImageJSCC(k=32)` with `train_jscc`, using the channel `pa(-3.0)`
    instead of `awgn`. Then compare, across IBOs, against the AWGN-trained model.
    """),
    todo(
        student="""
        m_pa = ImageJSCC(k=32)
        # TODO: train m_pa with train_jscc on the channel pa(-3.0), epochs=EPOCHS
        """,
        solution="""
        m_pa = ImageJSCC(k=32)
        train_jscc(m_pa, xtr, pa(-3.0), epochs=EPOCHS)
        """,
    ),
    code("""
    snr_grid = [5, 15, 25]
    cmp_ibos = [3, 0, -3, -6]
    fig, axs = plt.subplots(1, len(cmp_ibos), figsize=(14, 3.6), sharey=True)
    gains = {}
    for ax, ibo in zip(axs, cmp_ibos):
        a = evaluate_jscc(m_awgn, xte, yte, pa(ibo), snr_grid)["psnr"]
        b = evaluate_jscc(m_pa, xte, yte, pa(ibo), snr_grid)["psnr"]
        ax.plot(snr_grid, a, "o-", label="trained on AWGN"); ax.plot(snr_grid, b, "s-", label="trained with PA (IBO -3 dB)")
        ax.set_title(f"tested at IBO = {ibo} dB"); ax.set_xlabel("SNR Es/N0 (dB)")
        gains[ibo] = float(np.mean(np.array(b) - np.array(a)))
    axs[0].set_ylabel("Mean PSNR (dB)"); axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
    print("mean PSNR gain from retraining (dB):", {k: round(v, 2) for k, v in gains.items()})
    log_result("nb03.retrain_gain_db_by_test_ibo", {str(k): round(v, 2) for k, v in gains.items()})
    check("retraining does not hurt much at the matched IBO (-3 dB)", gains[-3] > -0.5)
    """),
    md("""
    ## 3. PAPR versus quality

    Another option is to *penalise* peaks directly. We add `weight * mean PAPR(dB)` to the loss
    (`papr_penalty`). In plain English: the training objective now trades pixel error against peakiness.
    We train with the PA at IBO = -3 dB in the loop for several weights.
    """),
    code("""
    weights = [0.0, 0.001, 0.003, 0.01] if not FAST else [0.0, 0.01]
    rows = []
    for w in weights:
        m = ImageJSCC(k=32)
        train_jscc(m, xtr, pa(-3.0), epochs=EPOCHS, aux_loss=papr_penalty(w) if w > 0 else None)
        p = np.mean(evaluate_jscc(m, xte, yte, pa(-3.0), [5, 15, 25])["psnr"])
        with torch.no_grad():
            papr = ch.ofdm_papr_db(m.encode(torch.tensor(xte).flatten(1))).mean().item()
        rows.append((w, papr, p))
        print(f"weight {w:<6} PAPR {papr:5.2f} dB   mean PSNR {p:5.2f} dB")
    plt.figure(figsize=(6, 4))
    plt.plot([r[1] for r in rows], [r[2] for r in rows], "o-")
    for w, pp, q in rows: plt.annotate(f"w={w}", (pp, q), textcoords="offset points", xytext=(4, 4))
    plt.xlabel("Mean transmit PAPR (dB)"); plt.ylabel("Mean PSNR over 5/15/25 dB (dB)")
    plt.title("PAPR penalty trade-off (PA at IBO = -3 dB)"); plt.show()
    log_result("nb03.papr_tradeoff", [{"weight": w, "papr_db": round(a, 2), "psnr_db": round(b, 2)} for w, a, b in rows])
    """),
]

QUESTIONS = [
    "Why does the 64-QAM link suffer much more from the PA than the 16-QAM link, and why is the learned link less sensitive?",
    "The model trained with the PA at IBO = -3 dB did worse than the AWGN-trained model when the PA was mild, and better when the PA was deep in compression. What does that tell you about when hardware-aware training is worth its cost, and what could you do if the operating point changes over time?",
    "A PAPR penalty lowers PAPR but may lower PSNR too. In a real handset with a limited battery, how would you decide where on this curve to operate?",
]
