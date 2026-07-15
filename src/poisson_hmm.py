"""PoissonHMM -- a faithful transfer of Young et al.'s ImputePGTA coupled-HMM.

ImputePGTA: hidden state along an ordered coordinate (genome position); transitions
follow a physical process (recombination); the emitted reads are a KNOWN thinning of
the copied latent template; the templates (parental haplotypes) are SHARED across
units and jointly inferred; inference is forward-backward; the output is a posterior
expectation.

Single-cell denoising analogue (this file):
  * ordered coordinate : cells ordered along a latent 1-D axis (PCA-1D of log counts)
  * hidden state       : which shared expression *template* a cell copies
  * transitions        : a sticky Markov chain -> local pooling of adjacent cells
  * emission           : counts ~ Poisson(lib * template), the thinning-aware model
  * shared templates   : phi (K x genes), jointly inferred across all cells (Baum-Welch)
  * output             : posterior-mean rate, then an empirical-Bayes shrinkage of each
                         cell's own counts toward that rate (the thinning posterior).

Cells borrow strength through the shared templates and the chain (adjacent cells tend
to share a state) -- NOT through a kNN diffusion graph.  Everything is a Poisson HMM.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import PCA
from scipy.special import logsumexp

from harness import resplit, metric_poisson, metric_mse


# --------------------------- ordering ---------------------------
def order_cells(C, seed=0):
    """1-D ordering of cells along the first PC of log-normalised counts (graph-free)."""
    C = C.tocsr().astype(np.float32)
    lib = np.asarray(C.sum(1)).ravel(); lib[lib == 0] = 1
    Xn = np.asarray(C.multiply(1.0 / lib[:, None]).todense(), np.float32)
    Xn = np.log1p(Xn * float(np.median(lib)))
    pc = PCA(n_components=1, random_state=seed).fit_transform(Xn).ravel()
    return np.argsort(pc)


# --------------------------- Poisson HMM (Baum-Welch) ---------------------------
def fit_hmm(C, K, n_iter=25, sticky=0.9, seed=0, eps=1e-8):
    """Sticky Poisson HMM over rows of C (already ordered). Returns (gamma, phi, lib).
    gamma[i,k]=P(state k | cell i);  phi[k,g]=shared template rate per unit library."""
    C = C.tocsr().astype(np.float32)
    n, g = C.shape
    lib = np.asarray(C.sum(1)).ravel().astype(np.float32); lib[lib == 0] = 1.0
    rng = np.random.RandomState(seed)

    # init templates from K quantile-bins of the ordering (already ordered rows)
    phi = np.zeros((K, g), np.float32)
    bins = np.array_split(np.arange(n), K)
    for k, idx in enumerate(bins):
        num = np.asarray(C[idx].sum(0)).ravel()
        phi[k] = (num + eps) / (lib[idx].sum() + eps)
    phi += eps

    # sticky transition matrix
    A = np.full((K, K), (1 - sticky) / max(K - 1, 1), np.float32)
    np.fill_diagonal(A, sticky)
    logA = np.log(A + eps)
    logpi = np.full(K, -np.log(K), np.float32)

    logphi = np.log(phi + eps)
    for _ in range(n_iter):
        # emission log-likelihood  E[i,k] = C_i . log(phi_k) - lib_i * sum(phi_k)
        E = (C @ logphi.T) - np.outer(lib, phi.sum(1))          # (n, K)
        # forward-backward in log space
        logalpha = np.empty((n, K), np.float32)
        logalpha[0] = logpi + E[0]
        for i in range(1, n):
            logalpha[i] = E[i] + logsumexp(logalpha[i - 1][:, None] + logA, axis=0)
        logbeta = np.zeros((n, K), np.float32)
        for i in range(n - 2, -1, -1):
            logbeta[i] = logsumexp(logA + (E[i + 1] + logbeta[i + 1])[None, :], axis=1)
        logg = logalpha + logbeta
        logg -= logsumexp(logg, axis=1, keepdims=True)
        gamma = np.exp(logg).astype(np.float32)                 # (n, K)
        # M-step: shared templates = pooled counts / pooled library within each state
        num = gamma.T @ C                                        # (K, g)
        den = (gamma * lib[:, None]).sum(0)[:, None] + eps       # (K, 1)
        phi = np.asarray(num) / den + eps
        logphi = np.log(phi)
    return gamma, phi, lib


def hmm_rate(gamma, phi, lib):
    """Posterior-mean rate per cell = lib * sum_k gamma_ik phi_k  (count scale)."""
    return (lib[:, None] * (gamma @ phi)).astype(np.float32)


# --------------------------- EB posterior + full denoise ---------------------------
def _eb(C, M, alpha):
    Cd = C.toarray().astype(np.float32) if sp.issparse(C) else np.asarray(C, np.float32)
    return (Cd + np.float32(alpha) * M) / np.float32(1.0 + alpha)


def denoise(C, K, sticky, alpha, n_iter=25, seed=0, order=None):
    C = C.tocsr().astype(np.float32)
    if order is None:
        order = order_cells(C, seed)
    inv = np.argsort(order)
    Co = C[order]
    gamma, phi, lib = fit_hmm(Co, K, n_iter=n_iter, sticky=sticky, seed=seed)
    M = hmm_rate(gamma, phi, lib)[inv]        # undo ordering -> original cell order
    return _eb(C, M, alpha)


# --------------------------- MCV self-calibration ---------------------------
GRID_K = [15, 30, 60]
GRID_STICKY = [0.9, 0.99]
GRID_ALPHA = [1.0, 3.0, 8.0, 1e9]


def poisson_hmm_denoise(Xtr, n_mcv=2, base_frac=0.9, seed=0, n_iter=25,
                        grid_K=None, grid_sticky=None, grid_alpha=None,
                        verbose=False, return_params=False):
    grid_K = grid_K or GRID_K; grid_sticky = grid_sticky or GRID_STICKY
    grid_alpha = grid_alpha or GRID_ALPHA
    folds = []
    for s in range(n_mcv):
        A, Bv = resplit(Xtr, base_frac, seed + 1 + s)
        Ao = A.tocsr(); folds.append((Ao, Bv, float(A.sum()), order_cells(Ao, seed)))
    ref_p = np.mean([abs(metric_poisson(Bv, A.toarray(), vs)) for A, Bv, vs, _ in folds]) or 1.0
    ref_m = np.mean([metric_mse(Bv, A.toarray()) for A, Bv, vs, _ in folds]) or 1.0

    best, bp = np.inf, None
    for K in grid_K:
        for st in grid_sticky:
            recons = []
            for A, Bv, vs, order in folds:
                inv = np.argsort(order)
                gamma, phi, lib = fit_hmm(A[order], K, n_iter=n_iter, sticky=st, seed=seed)
                recons.append((A, Bv, vs, hmm_rate(gamma, phi, lib)[inv]))
            for alpha in grid_alpha:
                pp, mm = [], []
                for A, Bv, vs, M in recons:
                    lam = _eb(A, M, alpha)
                    pp.append(metric_poisson(Bv, lam, vs)); mm.append(metric_mse(Bv, lam))
                obj = 0.5 * (np.mean(pp) / ref_p) + 0.5 * (np.mean(mm) / ref_m)
                if obj < best:
                    best, bp = obj, dict(K=K, sticky=st, alpha=alpha)
                    if verbose:
                        print(f"    K={K} sticky={st} alpha={alpha:g} -> {obj:.5f}", flush=True)
    if verbose:
        print("   chosen:", bp, "obj=%.5f" % best, flush=True)
    den = denoise(Xtr, bp["K"], bp["sticky"], bp["alpha"], n_iter=n_iter, seed=seed)
    return (den, bp) if return_params else den
