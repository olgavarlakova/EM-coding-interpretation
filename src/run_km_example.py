"""Section VI-A: Kaplan-Meier as EM for right-censored data (small example, followed by hand).

Run:  python src/run_km_example.py [--out DIR]
Prints every number quoted in Section VI-A and writes two TikZ/pgfplots figures to DIR (default: output/):
  fig_km_survival.tex   survival curves of the EM iterates vs Kaplan-Meier
  fig_km_bound.tex      l(p) and the lower bounds Q(p; p^t) + H_t along a line in parameter space
"""
import argparse
import os
import numpy as np

from em_km import e_step, m_step, loglik, Q, cond_entropy, em, kaplan_meier, support

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output"),
                    help="directory for the generated .tex figures (default: output/)")
OUT = parser.parse_args().out
os.makedirs(OUT, exist_ok=True)

np.set_printoptions(precision=4, suppress=True)

# Six subjects; delta = 0 means right-censored (the "+" in 3+, 6+).
y = np.array([2.0, 3.0, 5.0, 6.0, 8.0, 9.0])
d = np.array([1, 0, 1, 0, 1, 1])
t = support(y, d)
K = len(t)
p0 = np.full(K, 1 / K)
print("event times:", t, " censored at:", y[d == 0])

# ---- First iteration, by hand ----
W = e_step(y, d, t, p0)
print("\nE-step at p_0 = uniform; rows = subjects, columns = event times", t)
print(W)
print("M-step: p_1 =", m_step(W), "  (= column sums / n)")

# ---- Converge and compare to Kaplan-Meier ----
_, hist = em(y, d, p0, n_iter=200)
lls = np.array([h[1] for h in hist])
p_em = hist[-1][0]
_, p_km = kaplan_meier(y, d)
print("\np_0 =", p0, "\np_1 =", hist[1][0], "\np_2 =", hist[2][0])
print("log-likelihood by iteration:", lls[:6], "...", lls[-1])
print("monotone increase:", bool(np.all(np.diff(lls) >= -1e-12)))
idx = np.flatnonzero(np.abs(np.diff(lls)) < 1e-6)
print("iterations until |l(p^{t+1}) - l(p^t)| < 1e-6:", int(idx[0] + 1) if idx.size else "not reached")
#print("iterations until |l(p^{t+1}) - l(p^t)| < 1e-6:", int(np.argmax(np.abs(np.diff(lls)) < 1e-6)))
print("EM limit  p =", p_em)
print("KM        p =", p_km, "  max |diff| =", np.abs(p_em - p_km).max())
print("S(t) EM:", 1 - np.cumsum(p_em), " KM:", 1 - np.cumsum(p_km))
print("l(p_0), l(p_1), l(p_2), l(p_KM) =", [round(float(hist[i][1]), 4) for i in (0, 1, 2)], round(float(loglik(y, d, t, p_km)), 4))
print("code length in bits:", [round(float(-hist[i][1] / np.log(2)), 3) for i in (0, 1, 2)],
      " KM:", round(float(-loglik(y, d, t, p_km) / np.log(2)), 3))

# ---- Self-consistency: p_KM is a fixed point of the EM map ----
print("fixed-point residual ||EM(p_KM) - p_KM|| =",
      np.abs(m_step(e_step(y, d, t, p_km)) - p_km).max())

# ---- Bound check: l(p) >= Q(p; p_t) + H_t, equality at p_t ----
H0 = cond_entropy(y, d, t, p0)
print("\nH_0 =", H0, "(= ln 6 =", np.log(6), ")  Q(p0;p0) + H_0 =", Q(y, d, t, p0, p0) + H0,
      " l(p0) =", loglik(y, d, t, p0))
p_t = hist[2][0]
Ht = cond_entropy(y, d, t, p_t)
print("Bound at p_t (t=2): l =", loglik(y, d, t, p_t), " Q+H_t =", Q(y, d, t, p_t, p_t) + Ht)
rng = np.random.default_rng(0)
worst = min(loglik(y, d, t, q) - (Q(y, d, t, q, p_t) + Ht)
            for q in rng.dirichlet(np.ones(K), size=5000))
print("min over 5000 random p of l - (Q+H_t) =", worst, "(must be >= 0)")


# ---- TikZ figures (colours likcol, qcol, qcol2, thetacol, axiscol are defined in the paper's preamble) ----
def coords(xs, ys):
    return " ".join(f"({x:.5g},{v:.6g})" for x, v in zip(xs, ys))


def write(name, body):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(body)
    print("wrote", name)


AX = r"""\begin{tikzpicture}
\begin{axis}[
  width=0.98\columnwidth, height=5.4cm, font=\footnotesize,
  axis line style={axiscol}, tick style={axiscol},
  xlabel={%s}, ylabel={%s}, %s
]
"""
LEGEND = "legend style={font=\\scriptsize, draw=none, fill=none}"

# Survival curves of the iterates t = 0, 1, 3 and of Kaplan-Meier
grid = np.r_[0, t, t.max() + 1]
S_of = lambda p: np.r_[1.0, 1 - np.cumsum(p), 0.0]
curves = [(0, "dotted, line width=1.1pt, color=qcol2"),
          (1, "dashed, line width=1.1pt, color=qcol"),
          (3, "solid, line width=1.1pt, color=thetacol")]
body = AX % (r"time $\tau$", r"$\hat S_t(\tau)$",
             f"ymin=0, ymax=1.05, xmin=0, xmax=10, legend pos=north east, {LEGEND}")
for it, sty in curves:
    body += f"\\addplot[const plot, {sty}] coordinates {{{coords(grid, S_of(hist[it][0]))}}};\n"
    body += f"\\addlegendentry{{$t={it}$}}\n"
body += f"\\addplot[const plot, black, line width=0.7pt, densely dashed] coordinates {{{coords(grid, S_of(p_km))}}};\n"
body += "\\addlegendentry{Kaplan--Meier}\n"
body += "\\addplot[only marks, mark=+, mark size=3pt, black, forget plot] coordinates {(3,0.03) (6,0.03)};\n"
body += "\\end{axis}\n\\end{tikzpicture}\n"
write("fig_km_survival.tex", body)

# Bound along the line p(s) = p^0 + s (p^1 - p^0)
p0_, p1_ = hist[0][0], hist[1][0]
line = lambda s: p0_ + s * (p1_ - p0_)
s_grid = np.linspace(-0.5, 2.0, 60)
ok = [s for s in s_grid if (line(s) > 1e-9).all()]
body = AX % (r"$s$, where $p(s)=p^0+s\,(p^1-p^0)$", r"log-likelihood",
             f"legend pos=south east, {LEGEND}, ymax=-6.3")
body += f"\\addplot[smooth, likcol, line width=1.6pt] coordinates {{{coords(ok, [loglik(y, d, t, line(s)) for s in ok])}}};\n"
body += "\\addlegendentry{$\\ell(p)$}\n"
for tt, sty in [(0, "dashed, color=qcol, line width=1.2pt"), (1, "dotted, color=qcol2, line width=1.4pt")]:
    pt = hist[tt][0]
    Hs = cond_entropy(y, d, t, pt)
    body += f"\\addplot[smooth, {sty}] coordinates {{{coords(ok, [Q(y, d, t, line(s), pt) + Hs for s in ok])}}};\n"
    body += f"\\addlegendentry{{$Q(p;p^{tt})+H_{tt}$}}\n"
    body += f"\\addplot[only marks, mark=*, mark size=2.2pt, thetacol, forget plot] coordinates {{({float(tt)},{loglik(y, d, t, pt):.6g})}};\n"
body += "\\end{axis}\n\\end{tikzpicture}\n"
write("fig_km_bound.tex", body)
