from build_notebooks import code, md, todo

TITLE = "Part 0: Setup and channel simulation"
MINUTES = 30
OBJECTIVES = [
    "Check the environment and fix seeds so results are reproducible.",
    "Simulate AWGN and Rayleigh fading channels and verify them against theory.",
    "See what OFDM and a Rapp power amplifier do to a signal (PAPR, compression).",
]

CELLS = [
    code("""
    env_check()
    """),
    md("""
    ## 1. The AWGN channel

    $$y = x + n, \\qquad n \\sim \\mathcal{CN}(0, N_0), \\qquad \\mathrm{SNR} = E_s / N_0$$

    In plain English: the receiver sees the symbol plus random complex noise. Our symbols have
    average power $E_s = 1$, so the noise power is $N_0 = 10^{-\\mathrm{SNR_{dB}}/10}$.
    A higher SNR means smaller noise.
    """),
    code("""
    def qpsk(n, seed=0):
        g = torch.Generator().manual_seed(seed)
        b = torch.randint(0, 2, (2, n), generator=g) * 2 - 1
        return (torch.complex(b[0].float(), b[1].float()) / 2 ** 0.5).reshape(1, -1)

    def scatter(ax, y, title):
        y = y.flatten().numpy()
        ax.scatter(y.real, y.imag, s=2, alpha=0.4)
        ax.set_title(title); ax.set_xlabel("In-phase"); ax.set_ylabel("Quadrature")
        ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal")

    x = qpsk(3000)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, snr in zip(axs, [5, 15, 25]):
        scatter(ax, ch.awgn(x, snr), f"AWGN, SNR = {snr} dB")
    plt.tight_layout(); plt.show()
    """),
    md("**TODO 1.** Write your own AWGN channel. Then check that the noise power matches the formula."),
    todo(
        student="""
        def my_awgn(z, snr_db):
            \"\"\"Return z plus complex Gaussian noise with variance N0 = 10^(-snr_db/10).\"\"\"
            # TODO: compute n0, draw real and imaginary parts, each with variance n0 / 2
            return z   # placeholder: no noise yet
        """,
        solution="""
        def my_awgn(z, snr_db):
            n0 = 10 ** (-snr_db / 10)
            std = (n0 / 2) ** 0.5
            noise = torch.complex(torch.randn(z.shape), torch.randn(z.shape)) * std
            return z + noise
        """,
    ),
    code("""
    x = qpsk(200000)
    for snr in [0, 10, 20]:
        measured = (my_awgn(x, snr) - x).abs().pow(2).mean().item()
        expected = 10 ** (-snr / 10)
        print(f"SNR {snr:2d} dB: measured noise power {measured:.4f}, expected {expected:.4f}")
    check("noise power matches N0 at 10 dB",
          abs((my_awgn(x, 10) - x).abs().pow(2).mean().item() - 0.1) < 0.005)
    """),
    md("""
    ## 2. Rayleigh fading

    $$y = h\\,x + n, \\qquad h \\sim \\mathcal{CN}(0,1)$$

    In plain English: the channel also multiplies the symbol by a random complex gain $h$.
    Sometimes $|h|$ is tiny (a deep fade) and the symbol is almost lost. We assume the receiver
    knows $h$ and divides by it (zero forcing, ZF): $\\hat{x} = y / h$. This also amplifies the noise
    during deep fades, which is why fading is so much harsher than AWGN.
    """),
    code("""
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    scatter(axs[0], ch.rayleigh(x[:, :3000], 15, "zf"), "Rayleigh + ZF, SNR = 15 dB")
    _, h = ch.rayleigh(x[:, :20000], 15, "none")
    axs[1].hist(h.abs().pow(2).flatten().numpy(), bins=60, density=True)
    axs[1].set_xlabel("|h|^2 (channel power gain)"); axs[1].set_ylabel("Density")
    axs[1].set_title("Fading power gain (mean 1)")
    axs[2].axis("off")
    plt.tight_layout(); plt.show()
    """),
    md("""
    **TODO 2.** Bit error rate (BER) of Gray QPSK, with $\\gamma = E_s/N_0$ (linear):

    $$P_b^{\\text{AWGN}} = Q\\!\\left(\\sqrt{\\gamma}\\right), \\qquad
    P_b^{\\text{Rayleigh}} = \\tfrac12\\left(1 - \\sqrt{\\tfrac{\\gamma/2}{1+\\gamma/2}}\\right)$$

    In plain English: on AWGN the BER falls off exponentially fast with SNR. With Rayleigh fading
    it falls only like $1/\\gamma$, so you need far more SNR for the same BER.
    Here $Q(u) = \\tfrac12\\,\\mathrm{erfc}(u/\\sqrt2)$.
    """),
    todo(
        student="""
        from math import erfc, sqrt

        def ber_awgn_theory(snr_db):
            g = 10 ** (np.asarray(snr_db) / 10)
            # TODO: return Q(sqrt(g)) using erfc
            return np.full_like(g, 0.5)

        def ber_rayleigh_theory(snr_db):
            g = 10 ** (np.asarray(snr_db) / 10)
            # TODO: return 0.5 * (1 - sqrt((g/2) / (1 + g/2)))
            return np.full_like(g, 0.5)
        """,
        solution="""
        from math import erfc, sqrt

        def ber_awgn_theory(snr_db):
            g = 10 ** (np.asarray(snr_db) / 10)
            return np.array([0.5 * erfc(sqrt(v) / sqrt(2)) for v in g])

        def ber_rayleigh_theory(snr_db):
            g = 10 ** (np.asarray(snr_db) / 10)
            return 0.5 * (1 - np.sqrt((g / 2) / (1 + g / 2)))
        """,
    ),
    code("""
    from semcomlab.modulation import QAM
    qam = QAM(4)
    snrs = np.arange(0, 21, 2)
    n_bits = scale(400_000, 60_000)
    rng = np.random.RandomState(0)
    bits = rng.randint(0, 2, (1, n_bits))
    tx = torch.from_numpy(qam.modulate(bits).astype(np.complex64))

    def sim_ber(channel):
        return np.array([np.mean(qam.demodulate(channel(tx, s).numpy()) != bits) for s in snrs])

    ber_a = sim_ber(lambda z, s: ch.awgn(z, s))
    ber_r = sim_ber(lambda z, s: ch.rayleigh(z, s, "zf"))

    plt.figure(figsize=(6, 4))
    plt.semilogy(snrs, ber_a, "o", label="AWGN simulated")
    plt.semilogy(snrs, ber_awgn_theory(snrs), "-", label="AWGN theory")
    plt.semilogy(snrs, ber_r, "s", label="Rayleigh simulated")
    plt.semilogy(snrs, ber_rayleigh_theory(snrs), "--", label="Rayleigh theory")
    plt.xlabel("SNR Es/N0 (dB)"); plt.ylabel("Bit error rate"); plt.ylim(1e-5, 1)
    plt.title("QPSK: simulation vs theory"); plt.legend(); plt.show()

    i = list(snrs).index(10)
    check("AWGN theory within 25% of simulation at 10 dB",
          abs(ber_awgn_theory(snrs)[i] / max(ber_a[i], 1e-9) - 1) < 0.25)
    check("Rayleigh theory within 15% of simulation at 10 dB",
          abs(ber_rayleigh_theory(snrs)[i] / max(ber_r[i], 1e-9) - 1) < 0.15)
    """),
    md("""
    ## 3. OFDM and the power amplifier

    OFDM sums many subcarriers, so its time signal looks Gaussian and has big peaks.
    The peak-to-average power ratio is

    $$\\mathrm{PAPR} = \\frac{\\max_t |x(t)|^2}{\\mathrm{mean}_t |x(t)|^2}.$$

    In plain English: how tall the tallest peak is compared to the typical power.
    A power amplifier (PA) has a maximum output level. We model it with the Rapp function

    $$g(x) = \\frac{x}{\\left(1 + (|x|/A_{sat})^{2p}\\right)^{1/(2p)}}, \\qquad
    \\mathrm{IBO} = 10\\log_{10}\\frac{A_{sat}^2}{P_{avg}}$$

    In plain English: small inputs pass unchanged, large inputs get squashed to $A_{sat}$. The input
    back-off (IBO) says how far the average power sits below saturation. High IBO is linear but
    wastes power. Low IBO is efficient but clips the peaks. Negative IBO means the average power
    is already above saturation.

    **TODO 3.** Implement the Rapp function.
    """),
    todo(
        student="""
        def my_rapp(x, a_sat, p=2.0):
            # TODO: return x / (1 + (|x|/a_sat)^(2p))^(1/(2p))
            return x   # placeholder: perfectly linear amplifier
        """,
        solution="""
        def my_rapp(x, a_sat, p=2.0):
            r = x.abs().clamp_min(1e-12)
            return x / (1 + (r / a_sat) ** (2 * p)) ** (1 / (2 * p))
        """,
    ),
    code("""
    t = torch.linspace(0, 3, 300).to(torch.complex64)
    check("matches the library Rapp model",
          torch.allclose(my_rapp(t, 1.0, 2.0), ch.rapp_pa(t, 1.0, 2.0), atol=1e-5))
    plt.figure(figsize=(6, 4))
    for p in [1, 2, 5]:
        plt.plot(t.real, ch.rapp_pa(t, 1.0, p).abs(), label=f"Rapp p = {p}")
    plt.plot(t.real, t.real, "k:", label="ideal (linear)")
    plt.xlabel("Input amplitude |x| / A_sat"); plt.ylabel("Output amplitude / A_sat")
    plt.title("PA input-output curve (AM/AM)"); plt.legend(); plt.show()
    """),
    code("""
    n_sym = scale(3000, 400)
    plt.figure(figsize=(6, 4))
    for n_sub in [16, 64, 256]:
        z = qpsk(n_sub * n_sym, seed=1)
        papr = ch.ofdm_papr_db(z, n_sub).numpy()
        xs = np.linspace(2, 14, 100)
        plt.semilogy(xs, [(papr > v).mean() + 1e-5 for v in xs], label=f"{n_sub} subcarriers")
    plt.xlabel("PAPR threshold (dB)"); plt.ylabel("P(PAPR > threshold)")
    plt.title("OFDM PAPR distribution (CCDF)"); plt.ylim(1e-4, 1.2); plt.legend(); plt.show()
    """),
    code("""
    # 16-QAM through OFDM + PA at a clean SNR: only the PA distorts
    q16 = QAM(16)
    b = np.random.RandomState(2).randint(0, 2, (1, 4 * 64 * scale(40, 10)))
    z16 = torch.from_numpy(q16.modulate(b).astype(np.complex64))
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, ibo in zip(axs, [None, 6, -3]):
        y = ch.ofdm_pa_channel(z16, 40, ibo_db=ibo)
        scatter(ax, y, "no PA" if ibo is None else f"IBO = {ibo} dB")
    plt.tight_layout(); plt.show()
    """),
]

QUESTIONS = [
    "Why does Rayleigh fading need roughly 10 to 20 dB more SNR than AWGN for the same BER? What does the receiver lose in a deep fade?",
    "If OFDM peaks are so costly for the PA, why is OFDM still so popular? What would you trade away to reduce PAPR?",
    "In the 16-QAM scatter plots, which points are hurt most by the PA, the inner or the outer ones? What does this suggest for dense constellations?",
]
