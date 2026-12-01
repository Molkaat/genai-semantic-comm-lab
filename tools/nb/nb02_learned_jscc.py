from build_notebooks import code, md, todo

TITLE = "Part 2: Learned joint source-channel coding (JSCC)"
MINUTES = 60
OBJECTIVES = [
    "Train an encoder and decoder end to end through a differentiable channel.",
    "Compare learned JSCC against the best classical link and see graceful degradation.",
    "Apply the same idea to text with a small transformer.",
]

CELLS = [
    md("""
    ## The idea

    ```
    Input -> Encoder -> Power normalisation -> Channel -> Decoder -> Output
    ```

    There is no bit stream and no separate channel code. The encoder maps the image straight to
    k complex channel symbols. The decoder maps the noisy symbols straight to an image. We train
    both with gradient descent through the channel:

    $$\\min_{\\theta,\\phi}\\;\\mathbb{E}_{x,\\,\\mathrm{SNR}\\sim U[a,b],\\,n}\\big\\| x - g_\\phi\\big(\\mathrm{channel}(f_\\theta(x),\\mathrm{SNR})\\big)\\big\\|^2$$

    In plain English: pick an image, pick a random SNR, send it, and punish the decoder for any
    pixel error. Because SNR is random during training, the system learns to work over a range of
    conditions. Power normalisation forces the average symbol power to 1, so the encoder cannot
    cheat by shouting louder.
    """),
    code("""
    from semcomlab.data import load_digits_images, psnr, judge_classifier
    from semcomlab.models import ImageJSCC, train_jscc, evaluate_jscc
    from semcomlab.codec import digital_envelope

    xtr, ytr, xte, yte = load_digits_images()
    n_test = scale(360, 100)
    xte, yte = xte[:n_test], yte[:n_test]
    Xtr = torch.tensor(xtr).flatten(1)
    awgn = ch.make_channel("awgn")
    rayl = ch.make_channel("rayleigh", equalize="zf")
    EPOCHS = scale(100, 8)
    print(ImageJSCC(k=32))
    """),
    md("""
    **TODO 1.** Write the training loop yourself. One step: take a batch, draw one random SNR per
    example in [0, 20] dB, run `z = model.encode(xb)`, `xhat = model.decode(channel(z, snr))`,
    compute the MSE, and update. (Afterwards we use the packaged `train_jscc`, which is this loop.)
    """),
    todo(
        student="""
        def my_train(model, x_train, channel, epochs, lr=2e-3, batch=64, snr_range=(0.0, 20.0)):
            opt = torch.optim.Adam(model.parameters(), lr)
            losses = []
            for ep in range(epochs):
                perm = torch.randperm(len(x_train))
                for i in range(0, len(x_train), batch):
                    xb = x_train[perm[i:i + batch]]
                    # TODO: snr = torch.empty(len(xb)).uniform_(*snr_range)
                    # TODO: forward through encode, channel, decode; loss = mean squared error
                    # TODO: opt.zero_grad(); loss.backward(); opt.step()
                    pass
                losses.append(float("nan"))   # TODO: store the mean loss of the epoch
            return losses
        """,
        solution="""
        def my_train(model, x_train, channel, epochs, lr=2e-3, batch=64, snr_range=(0.0, 20.0)):
            opt = torch.optim.Adam(model.parameters(), lr)
            losses = []
            for ep in range(epochs):
                perm = torch.randperm(len(x_train))
                tot = 0.0
                for i in range(0, len(x_train), batch):
                    xb = x_train[perm[i:i + batch]]
                    snr = torch.empty(len(xb)).uniform_(*snr_range)
                    xhat = model.decode(channel(model.encode(xb), snr))
                    loss = ((xhat - xb) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    tot += loss.item() * len(xb)
                losses.append(tot / len(x_train))
            return losses
        """,
    ),
    code("""
    set_seed(SEED)
    m_awgn = ImageJSCC(k=32)
    losses = my_train(m_awgn, Xtr, awgn, EPOCHS)
    plt.figure(figsize=(5.5, 3.5)); plt.semilogy(losses)
    plt.xlabel("Epoch"); plt.ylabel("Training MSE"); plt.title("JSCC training on AWGN"); plt.show()
    check("training loss decreased", len(losses) > 1 and losses[-1] < losses[0])
    check("final training MSE below 0.03 (full run)", FAST or losses[-1] < 0.03)
    """),
    code("""
    # Rayleigh model with the packaged loop
    m_rayl = ImageJSCC(k=32)
    train_jscc(m_rayl, xtr, rayl, epochs=EPOCHS)

    snrs = np.arange(0, 34, 3) if not FAST else np.arange(0, 34, 6)
    res = {}
    for name, model, chan in [("AWGN", m_awgn, awgn), ("Rayleigh", m_rayl, rayl)]:
        res[name] = {"jscc": evaluate_jscc(model, xte, yte, chan, snrs),
                     "digital": digital_envelope(xte[:, 0], yte, snrs, chan)}

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for col, name in enumerate(["AWGN", "Rayleigh"]):
        r = res[name]
        axs[0, col].plot(snrs, r["jscc"]["psnr"], "o-", label="learned JSCC (k=32)")
        axs[0, col].plot(snrs, r["digital"]["psnr_env"], "ks--", label="best classical link (k=32)")
        axs[0, col].set_ylabel("Mean PSNR (dB)"); axs[0, col].set_title(name)
        axs[1, col].plot(snrs, r["jscc"]["acc"], "o-", label="learned JSCC")
        axs[1, col].plot(snrs, r["digital"]["acc_env"], "ks--", label="best classical link")
        axs[1, col].set_ylabel("Digit accuracy of a frozen classifier"); axs[1, col].set_xlabel("SNR Es/N0 (dB)")
    axs[0, 0].legend(); plt.tight_layout(); plt.show()

    for name in res:
        log_result(f"nb02.{name.lower()}.jscc_psnr", np.round(res[name]["jscc"]["psnr"], 2).tolist())
        log_result(f"nb02.{name.lower()}.jscc_acc", np.round(res[name]["jscc"]["acc"], 3).tolist())
        log_result(f"nb02.{name.lower()}.digital_psnr", res[name]["digital"]["psnr_env"].round(2).tolist())
        log_result(f"nb02.{name.lower()}.digital_acc", res[name]["digital"]["acc_env"].round(3).tolist())
    log_result("nb02.snr_db", [int(s) for s in snrs])
    """),
    md("""
    **Read the plot with care.** Two things stand out. First, the **shape**: the classical curve is
    flat and then collapses, while the learned curve bends slowly. Second, at high SNR the best
    classical configuration can reach a higher PSNR than our small learned model, because the learned
    model has a quality ceiling set by its size and training. Our codec is a toy and the images are only
    8x8, so do not quote the size of any gap as a general result. The next cell lists where each one wins.
    """),
    code("""
    for name in res:
        j = np.array(res[name]["jscc"]["psnr"]); dg = np.array(res[name]["digital"]["psnr_env"])
        print(f"{name}: learned JSCC has the higher PSNR at SNR (dB) = {snrs[j >= dg].tolist()}")
        print(f"{name}: best classical link has the higher PSNR at SNR (dB) = {snrs[dg > j].tolist()}")
    """),
    md("""
    **TODO 2.** Train a *mismatched* model: use `train_jscc` with `snr_range=(20, 20)`, so it only ever sees 20 dB. Then
    evaluate it on AWGN across the SNR grid. Does it still degrade gracefully?
    """),
    todo(
        student="""
        m_fixed = ImageJSCC(k=32)
        # TODO: train m_fixed on AWGN with snr_range=(20.0, 20.0) using train_jscc
        r_fixed = evaluate_jscc(m_fixed, xte, yte, awgn, snrs)
        """,
        solution="""
        m_fixed = ImageJSCC(k=32)
        train_jscc(m_fixed, xtr, awgn, snr_range=(20.0, 20.0), epochs=EPOCHS)
        r_fixed = evaluate_jscc(m_fixed, xte, yte, awgn, snrs)
        """,
    ),
    code("""
    plt.figure(figsize=(6.5, 4))
    plt.plot(snrs, res["AWGN"]["jscc"]["psnr"], "o-", label="trained on SNR in [0, 20] dB")
    plt.plot(snrs, r_fixed["psnr"], "s-", label="trained only at 20 dB")
    plt.xlabel("Test SNR Es/N0 (dB)"); plt.ylabel("Mean PSNR (dB)"); plt.legend()
    plt.title("Training-SNR mismatch (AWGN)"); plt.show()
    log_result("nb02.awgn.fixed20_psnr", np.round(r_fixed["psnr"], 2).tolist())
    i_low = int(np.argmin(np.abs(snrs - 3)))
    print(f"at {snrs[i_low]} dB: range-trained {res['AWGN']['jscc']['psnr'][i_low]:.1f} dB, "
          f"20-dB-only {r_fixed['psnr'][i_low]:.1f} dB")
    """),
    md("""
    ## Text with a small transformer

    Same idea, different source. Our toy corpus is made of synthetic sentences from a small
    grammar (for example "the red cat sees a small dog near the river"). We generate it on the fly, so no
    external data are needed. Each sentence has 11 token slots and a 36-word vocabulary.

    ```
    Tokens -> Embedding + position -> Transformer encoder -> Linear -> k=20 complex symbols
           -> Channel -> Linear -> Transformer layers -> Token logits
    ```

    **TODO 3.** Write `encode`. Steps: embed the tokens and add the positional embedding, run the transformer,
    flatten the (11 x d) features, project to `2*k` numbers, pair them into `k` complex symbols and normalise the power.
    Helpers: `ch.to_complex` and `ch.normalize_power`.
    """),
    code("""
    import torch.nn as nn
    from semcomlab.data import make_text_corpus, VOCAB, SEQ_LEN, decode_text

    class TextJSCC(nn.Module):
        def __init__(self, k=20, d=64, heads=4, layers=2):
            super().__init__()
            self.k, self.d = k, d
            self.emb = nn.Embedding(len(VOCAB), d)
            self.pos = nn.Parameter(torch.randn(SEQ_LEN, d) * 0.02)
            mk = lambda: nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True), layers)
            self.tr_enc, self.tr_dec = mk(), mk()
            self.to_sym = nn.Linear(SEQ_LEN * d, 2 * k)
            self.from_sym = nn.Linear(2 * k, SEQ_LEN * d)
            self.head = nn.Linear(d, len(VOCAB))

        def decode(self, y):
            h = self.from_sym(ch.to_real(y)).view(-1, SEQ_LEN, self.d)
            return self.head(self.tr_dec(h + self.pos))     # (B, SEQ_LEN, vocab)

        def forward(self, tok, snr, channel):
            return self.decode(channel(self.encode(tok), snr))
    """),
    todo(
        student="""
        def encode(self, tok):
            # TODO: h = self.tr_enc(self.emb(tok) + self.pos)
            # TODO: z = self.to_sym(h.flatten(1)) -> ch.to_complex -> ch.normalize_power
            return torch.zeros(len(tok), self.k, dtype=torch.complex64)   # placeholder

        TextJSCC.encode = encode
        """,
        solution="""
        def encode(self, tok):
            h = self.tr_enc(self.emb(tok) + self.pos)
            return ch.normalize_power(ch.to_complex(self.to_sym(h.flatten(1))))

        TextJSCC.encode = encode
        """,
    ),
    code("""
    def train_text(model, tok, channel, epochs, snr_range=(0.0, 20.0), lr=2e-3, batch=64):
        opt = torch.optim.Adam(model.parameters(), lr)
        for ep in range(epochs):
            perm = torch.randperm(len(tok))
            for i in range(0, len(tok), batch):
                tb = tok[perm[i:i + batch]]
                snr = torch.empty(len(tb)).uniform_(*snr_range)
                loss = nn.functional.cross_entropy(model(tb, snr, channel).flatten(0, 1), tb.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()

    @torch.no_grad()
    def text_acc(model, tok, channel, snr):
        set_seed(5)
        pred = model(tok, float(snr), channel).argmax(-1)
        mask = tok != 0                                    # ignore padding slots
        tok_acc = ((pred == tok) & mask).sum().item() / mask.sum().item()
        sent_acc = (((pred == tok) | ~mask).all(1)).float().mean().item()
        return tok_acc, sent_acc

    tr_tok = torch.tensor(make_text_corpus(scale(6000, 800), seed=1))
    te_tok = torch.tensor(make_text_corpus(scale(600, 150), seed=2))
    text_models = {}
    for name, chan in [("AWGN", awgn), ("Rayleigh", rayl)]:
        set_seed(SEED)
        m = TextJSCC(k=20)
        train_text(m, tr_tok, chan, scale(15, 1))
        text_models[name] = (m, chan)
    print("example sentence:", decode_text(te_tok[0].tolist()))
    """),
    md("""
    **Classical text baseline.** Fixed-length 6-bit token codes (a 36-word vocabulary), QAM, and
    optionally Hamming(7,4), using exactly the same bit pipe as Part 1. We use two configurations that need
    **at most 20 channel uses** per sentence: 16-QAM uncoded (17 uses) and 64-QAM with Hamming (20 uses).
    """),
    code("""
    from semcomlab.codec import bit_pipe, channel_uses
    w = 2 ** torch.arange(5, -1, -1)

    def digital_text_acc(tok, channel, snr, order, code_):
        bits = ((tok[..., None] >> torch.arange(5, -1, -1)) & 1).flatten(1).numpy().astype(np.int8)
        torch.manual_seed(5)
        rx = bit_pipe(bits, snr, channel, order, code_)
        rx_tok = (torch.tensor(rx, dtype=torch.int64).view(len(tok), SEQ_LEN, 6) * w).sum(-1).clamp(max=len(VOCAB) - 1)
        mask = tok != 0
        return (((rx_tok == tok) & mask).sum() / mask.sum()).item()

    print("channel uses:", channel_uses(SEQ_LEN * 6, 16, "none"), channel_uses(SEQ_LEN * 6, 64, "hamming74"))
    tsnrs = np.arange(0, 31, 3) if not FAST else np.arange(0, 31, 10)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    text_res = {}
    for ax, name in zip(axs, ["AWGN", "Rayleigh"]):
        m, chan = text_models[name]
        j = [text_acc(m, te_tok, chan, s)[0] for s in tsnrs]
        d1 = [digital_text_acc(te_tok, chan, s, 16, "none") for s in tsnrs]
        d2 = [digital_text_acc(te_tok, chan, s, 64, "hamming74") for s in tsnrs]
        ax.plot(tsnrs, j, "o-", label="learned JSCC (20 uses)")
        ax.plot(tsnrs, d1, "s--", label="6-bit tokens, 16-QAM (17 uses)")
        ax.plot(tsnrs, d2, "^--", label="6-bit tokens, 64-QAM + Hamming (20 uses)")
        ax.set_xlabel("SNR Es/N0 (dB)"); ax.set_ylabel("Token accuracy"); ax.set_title(name)
        text_res[name] = {"jscc": j, "dig16": d1, "dig64h": d2}
    axs[0].legend(fontsize=8); plt.tight_layout(); plt.show()
    log_result("nb02.text.snr_db", [int(s) for s in tsnrs])
    for n, r in text_res.items():
        for k_, v in r.items():
            log_result(f"nb02.text.{n.lower()}.{k_}", np.round(v, 3).tolist())
    check("text JSCC token accuracy at 30 dB above 90% (full run)",
          FAST or text_res["AWGN"]["jscc"][-1] > 0.9)
    """),
]

QUESTIONS = [
    "Why must the encoder output be power-normalised? What would training do if we allowed the encoder to scale its output freely?",
    "The model trained only at 20 dB is better at high SNR and worse at low SNR than the model trained over a range. What does this say about choosing the training SNR range, and when would a deployed JSCC meet an SNR outside it?",
    "For text, one wrong token can change the meaning of a sentence, while a few wrong pixels rarely change a digit. What does that say about choosing the loss and the metric?",
]
