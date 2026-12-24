"""EM for blind estimation of gain and noise variance in a BPSK receiver.

Model: y_i = h s_i + v_i,  s_i = +1/-1 with probability 1/2 each,  v_i ~ N(0, s2).
Observed: y_i.  Latent: z_i = s_i (the transmitted bit).  Parameters: theta = (h, s2).
The sign of h is not identifiable ((h, s2) and (-h, s2) give the same likelihood).

Notation as in the paper: l(theta) >= Q(theta; theta_t) + H_t, equality at theta = theta_t.
All quantities are in nats.
"""
import numpy as np


def e_step(y, h, s2):
    """Soft bits E[s_i | y_i] = tanh(h y_i / s2)."""
    return np.tanh(h * y / s2)


def m_step(y, soft):
    h = np.mean(y * soft)
    return h, np.mean(y**2) - h**2


def em_map(y, theta):
    return np.array(m_step(y, e_step(y, *theta)))


def loglik(y, h, s2):
    """Observed-data log-likelihood l(theta) = sum_i ln [ N(y_i; h, s2)/2 + N(y_i; -h, s2)/2 ]."""
    a = h * y / s2
    return np.sum(-0.5 * np.log(2 * np.pi * s2) - (y**2 + h**2) / (2 * s2)
                  + np.logaddexp(a, -a) - np.log(2))


def Q(y, theta, theta_t):
    h, s2 = theta
    soft = e_step(y, *theta_t)
    return np.sum(-np.log(2) - 0.5 * np.log(2 * np.pi * s2) - (y**2 - 2 * h * y * soft + h**2) / (2 * s2))


def cond_entropy(y, theta_t):
    """H_t = sum_i H(q_i), with q_i = p(s_i = +1 | y_i; theta_t)."""
    h, s2 = theta_t
    a = 2 * h * y / s2                                   # log-odds of s_i = +1
    q = 0.5 * (1 + np.tanh(a / 2))
    return np.sum(q * np.logaddexp(0, -a) + (1 - q) * np.logaddexp(0, a))


def em(y, theta0, tol=1e-12, max_iter=2000):
    """Iterate until theta stops moving. Returns an array of iterates, one row (h, s2) per t."""
    hist = [np.array(theta0, float)]
    for _ in range(max_iter):
        hist.append(em_map(y, hist[-1]))
        if np.abs(hist[-1] - hist[-2]).max() < tol:
            break
    return np.array(hist)


def missing_info(y, theta):
    """Missing information I_m(theta) = sum_i E_{s ~ p(s|y_i;theta)} {-Hess_theta ln p(s|y_i;theta)}.
    With a_i = h y_i / s2, ln p(s|y_i) = s a_i - ln(2 cosh a_i), so the expected Hessian is
    -sech^2(a_i) grad(a_i) grad(a_i)^T (the term in (s - tanh a_i) has zero mean)."""
    h, s2 = theta
    a = h * y / s2
    g = np.column_stack([y / s2, -h * y / s2**2])       # gradient of a_i w.r.t. (h, s2)
    return (g * (1 / np.cosh(a) ** 2)[:, None]).T @ g


def hessian(f, theta, eps=1e-4):
    """Central finite-difference Hessian of a scalar function of theta."""
    theta = np.asarray(theta, float)
    E = np.eye(len(theta)) * eps
    return np.array([[(f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej) + f(theta - ei - ej))
                      / (4 * eps**2) for ej in E] for ei in E])


def fraction_missing_info(y, theta):
    """I_o = -Hess l(theta), I_m as above, and the largest eigenvalue of (I_o + I_m)^{-1} I_m.
    Also returns -Hess Q(.; theta) at theta, which should equal I_o + I_m (identity (11) of the paper)."""
    Io = -hessian(lambda th: loglik(y, *th), theta)
    Im = missing_info(y, theta)
    Ic = -hessian(lambda th: Q(y, th, theta), theta)
    lam = np.abs(np.linalg.eigvals(np.linalg.solve(Io + Im, Im))).max()
    return Io, Im, Ic, lam


def rate(y, theta, eps=1e-6):
    """Spectral radius of the Jacobian of the EM map at theta (finite differences).
    At a fixed point this is the largest fraction of missing (Fisher) information."""
    J = np.column_stack([(em_map(y, theta + eps * e) - em_map(y, theta - eps * e)) / (2 * eps)
                         for e in np.eye(2)])
    return np.abs(np.linalg.eigvals(J)).max()
