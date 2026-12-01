from build_notebooks import code, md, todo

TITLE = "Part 4: Generative extension, sending semantic tokens"
MINUTES = 60
OBJECTIVES = [
    "Send a compact semantic representation (tokens from a frozen model) instead of pixels.",
    "Reconstruct with a generative decoder and answer a question from the received tokens.",
    "Measure a semantic metric, not only PSNR, and see when the two disagree.",
]

CELLS = [
    md("""
    ## The idea

    ```
    Image -> Frozen encoder -> 16-number embedding -> Tokenizer (4 tokens, 6 bits each)
          -> bits -> QAM -> Channel -> bits -> tokens -> Embedding lookup
          -> Generative decoder -> Image          (reconstruct)
          -> Linear probe       -> Digit label    (answer a question)
    ```

    We send **24 bits per image**, not pixels. The receiver uses a decoder that already knows what
    digits look like. When tokens arrive intact the image is good. When a token is wrong, the
    decoder still produces a clean-looking digit, just possibly the wrong one. That is a different
    failure than pixel noise, and PSNR does not capture it well.

    **Honest note on the "pretrained model".** To keep this notebook offline and fast, our frozen
    encoder and decoder are a small autoencoder that we pretrain *inside this notebook* on the
    training split, then freeze. It plays the role of a pretrained foundation model. Swapping in a
    real pretrained model (for example a small CLIP or a sentence encoder from a model hub) is a good
    extension. The repository does not include or test that.
    """),
    code("""
    import torch.nn as nn
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LogisticRegression
    from semcomlab.data import load_digits_images, psnr, judge_classifier
    from semcomlab.models import ImageJSCC, train_jscc, evaluate_jscc
    from semcomlab.codec import bit_pipe, channel_uses, digital_envelope, digital_link

    xtr, ytr, xte, yte = load_digits_images()
    n_test = scale(360, 100)
    xte, yte = xte[:n_test], yte[:n_test]
    Xtr, Xte = torch.tensor(xtr).flatten(1), torch.tensor(xte).flatten(1)
    judge = judge_classifier()
    D, NCH, CB = 16, 4, 64            # embedding size, number of tokens, codebook size
    BPT = int(np.log2(CB))            # bits per token = 6
    d = D // NCH

    # --- pretrain the "foundation model" (autoencoder), then freeze it
    set_seed(SEED)
    enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, D))
    dec = nn.Sequential(nn.Linear(D, 128), nn.ReLU(), nn.Linear(128, 64), nn.Sigmoid())
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 2e-3)
    for ep in range(scale(150, 15)):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            xb = Xtr[perm[i:i + 64]]
            loss = ((dec(enc(xb)) - xb) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    for p in list(enc.parameters()) + list(dec.parameters()):
        p.requires_grad_(False)
    with torch.no_grad():
        E_tr, E_te = enc(Xtr), enc(Xte)
        rec = dec(E_te).numpy()
    print(f"autoencoder without any channel: PSNR {psnr(Xte.numpy(), rec).mean():.1f} dB, "
          f"digit accuracy {(judge(rec) == yte).mean():.3f}")

    # --- tokenizer: one k-means codebook per chunk of the embedding (product quantisation)
    kms = [KMeans(CB, n_init=2, random_state=0).fit(E_tr[:, i * d:(i + 1) * d].numpy()) for i in range(NCH)]
    cbk = torch.tensor(np.stack([k.cluster_centers_ for k in kms]), dtype=torch.float32)   # (NCH, CB, d)
    print("codebook tensor:", tuple(cbk.shape), "-> bits per image:", NCH * BPT)
    """),
    md("""
    **TODO 1.** Quantise: for each chunk of the embedding, return the index of the nearest codeword
    (smallest squared Euclidean distance). Input `e` has shape `(N, D)`, output `(N, NCH)` of integers.
    Hint: reshape to `(N, NCH, d)` and compare with `cbk[None]` of shape `(1, NCH, CB, d)`.

    **TODO 2.** Convert tokens to bits and back. Each token becomes `BPT` bits, most significant bit first.
    """),
    todo(
        student="""
        def quantize(e):
            # TODO: return LongTensor (N, NCH) with the nearest codeword index per chunk
            return torch.zeros(len(e), NCH, dtype=torch.long)   # placeholder

        def tokens_to_bits(tok):
            # TODO: (N, NCH) ints -> (N, NCH*BPT) int8 array of 0/1, MSB first
            return np.zeros((len(tok), NCH * BPT), dtype=np.int8)   # placeholder

        def bits_to_tokens(bits):
            # TODO: (N, NCH*BPT) 0/1 array -> (N, NCH) LongTensor
            return torch.zeros(len(bits), NCH, dtype=torch.long)   # placeholder
        """,
        solution="""
        def quantize(e):
            chunks = e.reshape(len(e), NCH, d)
            dist = ((chunks[:, :, None, :] - cbk[None]) ** 2).sum(-1)    # (N, NCH, CB)
            return dist.argmin(-1)

        def tokens_to_bits(tok):
            return ((tok[..., None] >> torch.arange(BPT - 1, -1, -1)) & 1).reshape(len(tok), -1).numpy().astype(np.int8)

        def bits_to_tokens(bits):
            b = torch.as_tensor(bits, dtype=torch.int64).reshape(len(bits), NCH, BPT)
            return (b << torch.arange(BPT - 1, -1, -1)).sum(-1)
        """,
    ),
    md("""
    **TODO 3.** The semantic metric. Cosine similarity between two embeddings:

    $$\\cos(a, b) = \\frac{a \\cdot b}{\\|a\\|\\,\\|b\\|}$$

    In plain English: 1 means they point the same way (same meaning), 0 means unrelated. It ignores
    overall length. Return the **mean** over rows of two `(N, D)` tensors.
    """),
    todo(
        student="""
        def cosine_sim(a, b):
            # TODO: mean row-wise cosine similarity
            return 0.0   # placeholder
        """,
        solution="""
        def cosine_sim(a, b):
            return float(nn.functional.cosine_similarity(a, b, dim=1).mean())
        """,
    ),
    code("""
    def lookup(tok):                                  # tokens -> dequantised embedding
        return torch.stack([cbk[i][tok[:, i]] for i in range(NCH)], 1).reshape(len(tok), -1)

    tok_te, tok_tr = quantize(E_te), quantize(E_tr)
    check("bits round trip is exact", bool((bits_to_tokens(tokens_to_bits(tok_te)) == tok_te).all()) and tok_te.max() > 0)
    with torch.no_grad():
        clean = dec(lookup(tok_te)).numpy()
    print(f"tokens only, no channel: PSNR {psnr(Xte.numpy(), clean).mean():.1f} dB, accuracy {(judge(clean) == yte).mean():.3f}")
    check("embedding cosine after quantisation above 0.9", cosine_sim(lookup(tok_te), E_te) > 0.9)

    probe = LogisticRegression(max_iter=3000).fit(lookup(tok_tr).numpy(), ytr)   # 'answer a question' head
    """),
    code("""
    def run_link(decoder, channel, snr, qam_order=4, code_="none"):
        torch.manual_seed(0)
        rx_tok = bits_to_tokens(bit_pipe(tokens_to_bits(tok_te), snr, channel, qam_order, code_))
        emb = lookup(rx_tok)
        with torch.no_grad():
            img = decoder(emb).numpy()
        return {"tok_err": (rx_tok != tok_te).float().mean().item(),
                "psnr": float(psnr(Xte.numpy(), img).mean()),
                "acc_img": float((judge(img) == yte).mean()),         # semantic: judge on the reconstruction
                "acc_probe": float((probe.predict(emb.numpy()) == yte).mean()),   # semantic: answer from tokens
                "cos": cosine_sim(emb, E_te), "img": img}

    awgn = ch.make_channel("awgn")
    rayl = ch.make_channel("rayleigh", equalize="zf")
    snrs = np.arange(0, 21, 2) if not FAST else np.arange(0, 21, 5)
    print("channel uses: tokens QPSK =", channel_uses(NCH * BPT, 4, "none"),
          ", tokens QPSK+Hamming =", channel_uses(NCH * BPT, 4, "hamming74"))

    R = {"tok_qpsk": [run_link(dec, awgn, s, 4, "none") for s in snrs],
         "tok_qpsk_ham": [run_link(dec, awgn, s, 4, "hamming74") for s in snrs]}
    pix = digital_envelope(xte[:, 0], yte, snrs, awgn, k_symbols=24)
    set_seed(SEED)
    j24 = ImageJSCC(k=24); train_jscc(j24, xtr, awgn, epochs=scale(100, 8))
    jr = evaluate_jscc(j24, xte, yte, awgn, snrs)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    g = lambda key, name: [r[key] for r in R[name]]
    axs[0].plot(snrs, g("psnr", "tok_qpsk"), "o-", label="tokens, QPSK (12 uses)")
    axs[0].plot(snrs, g("psnr", "tok_qpsk_ham"), "s-", label="tokens, QPSK + Hamming (21 uses)")
    axs[0].plot(snrs, pix["psnr_env"], "ks--", label="pixel codec, best config (24 uses)")
    axs[0].plot(snrs, jr["psnr"], "^-", label="analog JSCC (24 uses)")
    axs[0].set_ylabel("Mean PSNR (dB)"); axs[0].legend(fontsize=7)
    axs[1].plot(snrs, g("acc_img", "tok_qpsk"), "o-"); axs[1].plot(snrs, g("acc_img", "tok_qpsk_ham"), "s-")
    axs[1].plot(snrs, pix["acc_env"], "ks--"); axs[1].plot(snrs, jr["acc"], "^-")
    axs[1].set_ylabel("Digit accuracy (frozen judge on the image)")
    axs[2].plot(snrs, g("cos", "tok_qpsk"), "o-", label="QPSK"); axs[2].plot(snrs, g("cos", "tok_qpsk_ham"), "s-", label="QPSK + Hamming")
    axs[2].set_ylabel("Embedding cosine similarity"); axs[2].legend()
    for a in axs: a.set_xlabel("SNR Es/N0 (dB)")
    plt.tight_layout(); plt.show()

    log_result("nb04.snr_db", [int(s) for s in snrs])
    for name in R:
        for key in ["psnr", "acc_img", "acc_probe", "cos", "tok_err"]:
            log_result(f"nb04.{name}.{key}", np.round(g(key, name), 3).tolist())
    log_result("nb04.pixel_envelope_psnr_k24", pix["psnr_env"].round(2).tolist())
    log_result("nb04.pixel_envelope_acc_k24", pix["acc_env"].round(3).tolist())
    log_result("nb04.analog_jscc_k24_psnr", np.round(jr["psnr"], 2).tolist())
    log_result("nb04.analog_jscc_k24_acc", np.round(jr["acc"], 3).tolist())
    log_result("nb04.tokens_only_clean", {"psnr": round(float(psnr(Xte.numpy(), clean).mean()), 2),
                                           "acc": round(float((judge(clean) == yte).mean()), 3)})
    """),
    md("""
    **What the curves say.** Be careful not to over-read them. The token link uses fewer channel uses
    (12 or 21) than the other schemes (24), it is a digital link, so it has a cliff, and its quality
    ceiling is set by the 24-bit tokenizer. In this toy setting the analog JSCC with 24 uses is better than
    the token link at every SNR. Tokens are not "better" here. Their value is different: they are compact,
    they can be protected with ordinary codes, and a pretrained model can compute on them. Compare the
    token link with the pixel codec at the same budget class to see the benefit of sending *meaning*
    instead of pixels.
    """),
    md("""
    **Look at the pictures.** At low SNR, a pixel codec gives a corrupted image. The token link gives a clean
    but sometimes *wrong* digit. The top row is the original.
    """),
    code("""
    s_show = 4.0
    idx = np.arange(8)
    pix_rec = digital_link(xte[:, 0], s_show, awgn, 24, 16, "hamming74")
    tok_rec = run_link(dec, awgn, s_show, 4, "hamming74")["img"]
    fig, axs = plt.subplots(3, 8, figsize=(11, 4.5))
    for c, i in enumerate(idx):
        for r, (im, t) in enumerate([(xte[i, 0], "original"), (pix_rec[i], "pixel codec"), (tok_rec[i].reshape(8, 8), "tokens")]):
            axs[r, c].imshow(im, cmap="gray", vmin=0, vmax=1); axs[r, c].axis("off")
            if c == 0: axs[r, c].set_title(t, fontsize=9, loc="left")
    plt.suptitle(f"SNR = {s_show:.0f} dB. Same 24-channel-use budget class, different failure modes"); plt.show()
    """),
    md("""
    ## Hardware and fading

    The token link is a digital link, so it inherits everything from Parts 1 and 3. Here it runs through
    Rayleigh fading and through OFDM + PA at two back-off levels (QPSK + Hamming, 12 dB SNR).
    """),
    code("""
    chans = {"AWGN": awgn, "Rayleigh": rayl,
             "OFDM+PA IBO 3 dB": ch.make_channel("ofdm_pa", ibo_db=3.0),
             "OFDM+PA IBO -3 dB": ch.make_channel("ofdm_pa", ibo_db=-3.0)}
    tab = {n: run_link(dec, c, 12.0, 4, "hamming74") for n, c in chans.items()}
    print(f"{'channel':20s} token err   PSNR   acc(img)  acc(probe)")
    for n, r in tab.items():
        print(f"{n:20s} {r['tok_err']:9.3f} {r['psnr']:6.1f} {r['acc_img']:9.3f} {r['acc_probe']:11.3f}")
    log_result("nb04.channels_at_12db", {n: {k: round(v, 3) for k, v in r.items() if k != "img"} for n, r in tab.items()})
    """),
    md("""
    ## A noise-aware decoder

    We can fine-tune the **decoder only** on tokens that were randomly corrupted, so it learns what to do
    with wrong tokens. We flip each token bit with a probability drawn from [0, 0.2].
    """),
    code("""
    import copy
    def corrupt(tok, p):
        flips = (torch.rand(*tok.shape, BPT) < p).long()
        return tok ^ (flips * (1 << torch.arange(BPT - 1, -1, -1))).sum(-1)

    set_seed(SEED)
    dec_r = copy.deepcopy(dec)
    for p_ in dec_r.parameters(): p_.requires_grad_(True)
    o2 = torch.optim.Adam(dec_r.parameters(), 1e-3)
    for ep in range(scale(80, 8)):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 64):
            ix = perm[i:i + 64]
            p_ = float(torch.rand(1)) * 0.2
            loss = ((dec_r(lookup(corrupt(tok_tr[ix], p_))) - Xtr[ix]) ** 2).mean()
            o2.zero_grad(); loss.backward(); o2.step()
    for p_ in dec_r.parameters(): p_.requires_grad_(False)

    Rr = [run_link(dec_r, awgn, s, 4, "none") for s in snrs]
    plt.figure(figsize=(6.5, 4))
    plt.plot(snrs, g("acc_img", "tok_qpsk"), "o-", label="standard decoder")
    plt.plot(snrs, [r["acc_img"] for r in Rr], "s-", label="noise-aware decoder")
    plt.xlabel("SNR Es/N0 (dB)"); plt.ylabel("Digit accuracy on the reconstruction"); plt.legend()
    plt.title("Tokens over QPSK (no channel code)"); plt.show()
    log_result("nb04.noise_aware.acc_img", np.round([r["acc_img"] for r in Rr], 3).tolist())
    log_result("nb04.noise_aware.psnr", np.round([r["psnr"] for r in Rr], 2).tolist())
    """),
]

QUESTIONS = [
    "At low SNR the token decoder outputs clean but possibly wrong digits, while the pixel codec outputs noisy images. Which failure is more dangerous for an application such as remote driving or medical imaging, and why?",
    "The noise-aware decoder helps at low SNR but costs quality at high SNR. How could the receiver know which regime it is in, and what would you change in the system to avoid the trade-off?",
    "Token indices come from k-means, so flipping the most significant bit of an index is no worse than flipping the least significant one. How would you design the codebook labelling so that likely bit errors cause small semantic changes?",
]
