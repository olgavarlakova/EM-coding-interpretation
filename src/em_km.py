"""EM for right-censored data = Kaplan-Meier (Efron's "redistribute to the right").

Model: lifetime T has a pmf p on the distinct event times t_1 < ... < t_K (theta = p).
Observed: (y_i, delta_i); delta_i = 1 -> T_i = y_i observed; delta_i = 0 -> only T_i > y_i is known.
Latent variable for a censored sample: z_i = T_i in {t_k : t_k > y_i}.
The largest observation must be an event so that the pmf is proper (standard convention).

Notation as in the paper: Q(p; p_t) = sum_i E_{z~p(z|x_i;p_t)}[ln p(x_i, z; p)],
l(p) >= Q(p; p_t) + H_t, with H_t = -sum_i E[ln p(z|x_i;p_t)]; equality at p = p_t.
"""
import numpy as np


def support(y, d):
    return np.unique(y[d == 1])


def weights(y, d, t, p):
    """W[i, k] = P(T_i = t_k | x_i; p): one-hot for events, renormalised tail of p for censored."""
    n, K = len(y), len(t)
    W = np.zeros((n, K))
    for i in range(n):
        if d[i] == 1:
            W[i, t == y[i]] = 1.0
        else:
            tail = t > y[i]
            W[i, tail] = p[tail] / p[tail].sum()
    return W


def e_step(y, d, t, p):
    return weights(y, d, t, p)


def m_step(W):
    return W.sum(axis=0) / len(W)


def loglik(y, d, t, p):
    """Observed-data log-likelihood: sum_events ln p(y_i) + sum_censored ln P(T > y_i)."""
    ll = 0.0
    for yi, di in zip(y, d):
        ll += np.log(p[t == yi][0]) if di == 1 else np.log(p[t > yi].sum())
    return ll


def Q(y, d, t, p, p_t):
    W = weights(y, d, t, p_t)
    return float((W * np.log(p)[None, :]).sum())


def cond_entropy(y, d, t, p_t):
    """H_t = -sum_i E[ln p(z|x_i;p_t)] (only censored samples contribute)."""
    W = weights(y, d, t, p_t)
    nz = W > 0
    return float(-(W[nz] * np.log(W[nz])).sum())


def em(y, d, p0, n_iter=100):
    t = support(y, d)
    p = np.array(p0, float)
    hist = [(p.copy(), loglik(y, d, t, p))]
    for _ in range(n_iter):
        p = m_step(e_step(y, d, t, p))
        hist.append((p.copy(), loglik(y, d, t, p)))
    return t, hist


def kaplan_meier(y, d):
    """Product-limit estimator: returns event times t and pmf p (jumps of 1 - S)."""
    t = support(y, d)
    S, p = 1.0, []
    for tk in t:
        n_risk = (y >= tk).sum()
        d_k = ((y == tk) & (d == 1)).sum()
        S_new = S * (1 - d_k / n_risk)
        p.append(S - S_new)
        S = S_new
    return t, np.array(p)
