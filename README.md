# A coding interpretation of the EM algorithm: numerical examples

Code for the numerical examples (Section VI) of the lecture note *A coding interpretation of the EM algorithm*
by Cristian R. Rojas and Olga Varlakova.

<!-- TODO before publishing: add the paper reference and the Zenodo DOI here. -->

Each script prints every number quoted in its section of the paper, runs the checks described below, and
writes the paper's figure as a TikZ/pgfplots snippet.

## Quick start

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/run_km_example.py      # Section VI-A, about 1 second
.venv/bin/python src/run_bpsk_example.py    # Section VI-B, about 10 seconds
```

Generated figures go to `output/` (use `--out DIR` to change this). The output is deterministic: random seeds
are fixed. The files in `expected_output/` are the printed output of a reference run, so you can compare
(`.venv/bin/python src/run_km_example.py | diff - expected_output/run_km_example.txt`; the last digits of
floating-point numbers may differ between numpy/scipy versions and machines).

Tested with Python 3.12, numpy 2.5, and scipy 1.18.

## What is here

| Script | Paper section | Figure produced | Module |
|---|---|---|---|
| `src/run_km_example.py` | VI-A Kaplan–Meier as EM for censored data | `fig_km_survival.tex` (Fig. 3), `fig_km_bound.tex` (Fig. 4) | `src/em_km.py` |
| `src/run_bpsk_example.py` | VI-B Blind gain and noise estimation in a receiver | `fig_bpsk_convergence.tex` (Fig. 5) | `src/em_bpsk.py` |

Each module has the E-step, the M-step, the observed-data log-likelihood `loglik` (l), the surrogate `Q`, and the
conditional entropy `cond_entropy` (H_t), so that l(theta) >= Q(theta; theta_t) + H_t with equality at theta_t.

### Kaplan–Meier (6 subjects, followed by hand)
Times 2, 3+, 5, 6+, 8, 9 (+ = censored). The script prints the first E-step and M-step, and checks that
- l increases at every iteration and the EM limit equals the Kaplan–Meier estimator (difference about 1e-17);
- Kaplan–Meier is a fixed point of the EM map (self-consistency);
- l(p) >= Q(p; p^t) + H_t on 5000 random pmfs, with equality at p^t.

### Receiver (100 000 samples)
Model y = h s + noise with equiprobable bits s = ±1; the bits are the latent variables. SNR 6, 0 and −3 dB,
true h = 1. The script checks that
- l increases and the EM limit equals a direct numerical maximization of l (BFGS);
- l >= Q + H_t on 500 random parameter values, with equality at theta_t;
- the observed convergence factor of EM equals the largest eigenvalue of the Jacobian of the EM map, and of
  (I_o + I_m)^{-1} I_m, the fraction of missing information;
- -Hess Q = I_o + I_m at the limit (identity (11) of the paper);
- h = 0 is a fixed point of EM that is a saddle point, not a maximum.

Key results: estimates h = 0.9985, 0.9965, 0.9883 and convergence factors 0.20, 0.80, 0.94 per iteration at
6, 0 and −3 dB.

## Using the figures in LaTeX
The `.tex` files are bare `tikzpicture` environments. Load `pgfplots` (with `\pgfplotsset{compat=1.16}`) and
define the colours `likcol`, `qcol`, `qcol2`, `thetacol` and `axiscol` (see the preamble of the paper), then
`\input{fig_km_survival}` inside a `figure` environment.

## License
MIT, see `LICENSE`.
