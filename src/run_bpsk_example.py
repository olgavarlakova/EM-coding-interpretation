"""Numerical example (large data): blind gain and noise estimation in a BPSK receiver.

Run:  python src/run_bpsk_example.py [--out DIR]
Prints every number quoted in Section VI-B and writes fig_bpsk_convergence.tex (TikZ/pgfplots) to DIR
(default: output/). The TikZ colours likcol, qcol, thetacol, axiscol are defined in the paper's preamble.
"""
import argparse
import os
import numpy as np
from scipy.optimize import minimize

from em_bpsk import em, em_map, loglik, Q, cond_entropy, rate, fraction_missing_info

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output"),
                    help="directory for the generated .tex figure (default: output/)")
OUT = parser.parse_args().out
os.makedirs(OUT, exist_ok=True)

N = 100_000
H_TRUE = 1.0
SNRS_DB = [6, 0, -3]
THETA0 = (0.5, 1.0)
STYLES = ["solid, color=likcol", "dashed, color=qcol", "dotted, color=thetacol"]

rng = np.random.default_rng(1)
s = rng.choice([-1.0, 1.0], size=N)          # the same bits and noise shape for all SNRs
w = rng.standard_normal(N)

plots = []
for snr, style in zip(SNRS_DB, STYLES):
    s2_true = H_TRUE**2 / 10 ** (snr / 10)
    y = H_TRUE * s + np.sqrt(s2_true) * w
    hist = em(y, THETA0)
    hat = hist[-1]
    lls = np.array([loglik(y, *th) for th in hist])
    Hz = cond_entropy(y, hat) / N / np.log(2)
    err = np.abs(hist[:, 0] - hat[0])
    k = np.flatnonzero((err > 1e-9) & (err < 1e-4))
    observed = np.exp(np.mean(np.diff(np.log(err[k])))) if len(k) > 1 else np.nan

    print(f"\n=== SNR {snr} dB (true h={H_TRUE}, s2={s2_true:.4f}) ===")
    print(f"estimate h={hat[0]:.8f}, s2={hat[1]:.8f}")
    print(f"as reported in the paper: ({hat[0]:.3f}, {hat[1]:.3f})")
    print("iterations to |h_t - h_hat| < 1e-6:", int(np.argmax(err < 1e-6)))
    print(f"bits given back per sample H(s|y) = {Hz:.4f}")
    print(f"rate: Jacobian {rate(y, hat):.4f}, observed error ratio {observed:.4f}")
    Io, Im, Ic, lam = fraction_missing_info(y, hat)
    print(f"fraction of missing information, largest eigenvalue of (Io+Im)^-1 Im: {lam:.4f}")
    print("check -Hess Q = Io + Im (identity (11)), max |(-Hess Q) - (Io + Im)| / max|Io + Im|:",
          np.abs(Ic - (Io + Im)).max() / np.abs(Io + Im).max())
    print("per-sample Io/n:\n", Io / N, "\nper-sample Im/n:\n", Im / N)
    print("hard-decision bit error rate:", np.mean(np.sign(y * hat[0]) != s))

    # checks
    print("check monotone l:", bool(np.all(np.diff(lls) >= -1e-7)))
    res = minimize(lambda p: -loglik(y, p[0], np.exp(p[1])) / N, [THETA0[0], np.log(THETA0[1])],
                   method="BFGS", options={"gtol": 1e-10})
    print("check direct ML, max |diff|:", np.abs(np.array([res.x[0], np.exp(res.x[1])]) - hat).max())
    th_t = hist[1]
    Ht = cond_entropy(y, th_t)
    print("check bound, l - (Q + H_t) at theta_t:", loglik(y, *th_t) - (Q(y, th_t, th_t) + Ht))
    gaps = [loglik(y, *th) - (Q(y, th, th_t) + Ht)
            for th in zip(rng.uniform(-2, 2, 500), rng.uniform(0.1, 3, 500))]
    print("check bound, min gap over 500 random theta:", min(gaps))
    print("check fixed point residual:", np.abs(em_map(y, hat) - hat).max())

    # h = 0 is a fixed point that is not a maximum
    m2 = np.mean(y**2)
    zero = np.array([0.0, m2])
    print("h=0: EM moves it by", np.abs(em_map(y, zero) - zero).max(),
          "| l(0) - l(hat) =", loglik(y, *zero) - loglik(y, *hat))
    print("     nearby: along the ridge s2=m2-h^2:", loglik(y, 0.2, m2 - 0.04) - loglik(y, *zero),
          "| h only:", loglik(y, 0.2, m2) - loglik(y, *zero))

    t = np.flatnonzero(err > 1e-8)
    plots.append((snr, style, t, err[t]))

# ---- TikZ figure ----
tex = r"""\begin{tikzpicture}
\begin{semilogyaxis}[
  width=0.98\columnwidth, height=5.4cm, font=\footnotesize,
  axis line style={axiscol}, tick style={axiscol},
  xlabel={iteration $t$}, ylabel={$|h_t-\hat h|$}, xmin=0, ymin=1e-8, ymax=2,
  legend pos=north east, legend style={font=\scriptsize, draw=none, fill=none}
]
"""
for snr, style, t, e in plots:
    pts = " ".join(f"({i},{v:.4g})" for i, v in zip(t, e))
    tex += f"\\addplot[{style}, line width=1.2pt] coordinates {{{pts}}};\n"
    tex += f"\\addlegendentry{{SNR $={snr}$ dB}}\n"
tex += "\\end{semilogyaxis}\n\\end{tikzpicture}\n"
with open(os.path.join(OUT, "fig_bpsk_convergence.tex"), "w") as f:
    f.write(tex)
print("\nwrote fig_bpsk_convergence.tex")
