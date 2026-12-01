from build_notebooks import code, md, todo

TITLE = "Part 5: Open-ended challenge"
MINUTES = 90
OBJECTIVES = [
    "Design and train an image JSCC for a realistic channel (OFDM + Rapp PA + fading).",
    "Beat a fixed baseline on a fixed, held-out evaluation, and explain why.",
    "Report your result honestly, including what did not work.",
]

CELLS = [
    md("""
    ## The task

    Build the best learned image link for this channel:

    ```
    Image -> Encoder -> OFDM (64 subcarriers, 4x oversampling) -> Rapp PA (IBO = -3 dB)
          -> flat Rayleigh fading per OFDM symbol (receiver knows the fade) -> AWGN -> Decoder -> Image
    ```

    **Rules**

    - Exactly **k = 32** complex channel uses per 8x8 image (the harness checks this).
    - At most **200,000 trainable parameters** (the harness checks this).
    - Train only on the training split. The score uses the fixed held-out split. Never train on it.
    - CPU training must finish in about 5 minutes.
    - **Score** = mean PSNR over SNR in {0, 5, 10, 15, 20} dB. Also report digit accuracy and PAPR.

    Your model needs the same interface as `ImageJSCC`: methods `encode(x)` returning complex symbols
    of shape `(B, 32)` and `decode(y)`, and `forward(x, snr_db, channel)`.

    **Ideas** (pick one or combine, and test each one on its own): train with the true channel in the loop,
    a wider or deeper network, a PAPR penalty, a better training SNR range, a different loss
    (for example add a classification term), giving the decoder the fade amplitude as side information,
    a learning-rate schedule.

    The grading rubric is in `docs/GRADING_RUBRIC.md`.
    """),
    code("""
    from semcomlab import challenge
    from semcomlab.data import load_digits_images
    from semcomlab.models import ImageJSCC, train_jscc

    xtr, ytr, xte, yte = load_digits_images()
    EPOCHS = scale(100, 8)

    # Reference baseline: a plain JSCC trained on AWGN only
    set_seed(SEED)
    baseline = ImageJSCC(k=challenge.K)
    train_jscc(baseline, xtr, ch.make_channel("awgn"), epochs=EPOCHS)
    base_score = challenge.score(baseline)
    print("baseline:", base_score)
    log_result("nb05.baseline", base_score)
    """),
    md("""
    **Your turn.** Write `build_and_train()` and return a trained model. The placeholder returns the baseline,
    so this notebook runs as is. Replace it with your design and keep a short log of what you tried.
    """),
    todo(
        student="""
        def build_and_train():
            # TODO: build your model, train it on xtr with train_jscc (or your own loop)
            #       using challenge.challenge_channel() (or a mix of channels), and return it.
            return baseline   # placeholder: the baseline itself

        my_model = build_and_train()
        """,
        solution="""
        def build_and_train():
            set_seed(SEED)
            model = ImageJSCC(k=challenge.K, hidden=256)          # about 198k parameters
            train_jscc(model, xtr, challenge.challenge_channel(), snr_range=(0.0, 20.0),
                       epochs=scale(150, 8))                       # PA and fading in the loop
            return model

        my_model = build_and_train()
        """,
    ),
    code("""
    my_score = challenge.score(my_model)
    print("yours   :", my_score)
    check("valid submission (k = 32 and parameter limit)", my_score["valid"])
    gain = my_score["mean_psnr"] - base_score["mean_psnr"]
    print(f"gain over baseline: {gain:+.2f} dB mean PSNR")
    log_result("nb05.solution", my_score)

    plt.figure(figsize=(6.5, 4))
    plt.plot(challenge.SNRS, base_score["psnr_per_snr"], "o-", label="baseline (AWGN-trained)")
    plt.plot(challenge.SNRS, my_score["psnr_per_snr"], "s-", label="yours")
    plt.xlabel("SNR Es/N0 (dB)"); plt.ylabel("Mean PSNR (dB)"); plt.legend()
    plt.title("Challenge channel: OFDM + PA (IBO -3 dB) + Rayleigh"); plt.show()
    """),
    md("""
    ## What to hand in

    1. This notebook, run top to bottom, with your final `build_and_train()`.
    2. A short written report (one page): what you tried, a table of **every** variant with its score
       (including failures), your best result, and what you think explains it.
    """),
]

QUESTIONS = [
    "Which single change gave you the biggest gain, and how do you know it was that change and not randomness (did you try another seed)?",
    "Where would your design break first if the real amplifier had phase distortion (AM/PM) or the fading were not known to the receiver?",
    "If you could change the metric, what would you measure instead of PSNR for an actual application, and would your ranking of designs change?",
]
