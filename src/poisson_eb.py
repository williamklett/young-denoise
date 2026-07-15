"""PoissonEB -- a genuine transfer of Young et al.'s ImputePGTA backbone.

ImputePGTA reconstructs each embryo genome as a mosaic COPIED FROM a small set of
latent templates (parental haplotypes) SHARED across all siblings, jointly inferring
the templates and each unit's copying, under a KNOWN thinning emission, and outputs
POSTERIOR expectations.  The single-cell analogue used here:

  * latent templates  H (K x genes)  -- shared expression programs (the haplotypes)
  * per-cell loadings W (cells x K)   -- how each cell copies the programs (the mosaic)
  * emission          C ~ Poisson(thinning * W H)  -- the known binomial thinning
  * joint inference   Poisson (KL) NMF by multiplicative EM, linear in #cells
  * output            empirical-Bayes POSTERIOR MEAN rate (Gamma-Poisson shrinkage of
                      each cell's own counts toward its shared-template reconstruction)

There is no cell-cell graph and no diffusion: cells borrow strength ONLY through the
jointly-inferred shared templates, exactly as siblings borrow strength through shared
parental haplotypes.  Rank K and the posterior shrinkage are chosen by molecular
cross-validation (the thinning-aware self-calibration).
"""
import numpy as np
import scipy.sparse as sp

from harness import resplit, metric_poisson, metric_mse


# --------------------------- Poisson (KL) NMF by EM ---------------------------
def _wh_at_nonzeros(W, H, rows, cols, chunk=2_000_000):
    """Compute (W H)_{ij} only at the given (rows, cols) support, memory-bounded."""
    out = np.empty(rows.shape[0], dtype=np.float32)
    for s in range(0, rows.shape[0], chunk):
        r = rows[s:s + chunk]; c = cols[s:s + chunk]
        out[s:s + chunk] = np.einsum("ik,ik->i", W[r], H[:, c].T, optimize=True)
    return out


def poisson_nmf(C, K, n_iter=60, seed=0, eps=1e-6):
    """KL-divergence NMF (Poisson likelihood) via multiplicative EM. C: csr counts."""
    C = C.tocsr().astype(np.float32)
    n, g = C.shape
    rows, cols = C.nonzero()
    cdata = C.data.astype(np.float32)
    rng = np.random.RandomState(seed)
    scale = np.sqrt(C.mean() / K) + eps
    W = (rng.rand(n, K).astype(np.float32) + 0.1) * scale
    H = (rng.rand(K, g).astype(np.float32) + 0.1) * scale
    onesW = None
    for _ in range(n_iter):
        wh = _wh_at_nonzeros(W, H, rows, cols) + eps
        ratio = sp.csr_matrix((cdata / wh, (rows, cols)), shape=(n, g))
        # H update:  H *= (W^T R) / (W^T 1);   W^T 1 = column sums of W
        Wsum = W.sum(0)[:, None] + eps
        H *= (W.T @ ratio) / Wsum
        np.clip(H, eps, None, out=H)
        # W update (reuse same ratio):  W *= (R H^T) / (1 H^T);  1 H^T = row sums of H
        Hsum = H.sum(1)[None, :] + eps
        W *= (ratio @ H.T) / Hsum
        np.clip(W, eps, None, out=W)
    return W, H


# --------------------------- empirical-Bayes posterior mean ------------------
def _reconstruct(W, H):
    return (W @ H).astype(np.float32)


def _eb_posterior(C, M, alpha):
    """Gamma-Poisson posterior mean: shrink counts C toward prior mean M by strength a.
    lambda_hat = (C + alpha*M) / (1 + alpha).  alpha=0 -> raw, alpha->inf -> templates."""
    Cd = C.toarray().astype(np.float32) if sp.issparse(C) else np.asarray(C, np.float32)
    return (Cd + np.float32(alpha) * M) / np.float32(1.0 + alpha)


def denoise(C, K, alpha, n_iter=60, seed=0):
    W, H = poisson_nmf(C, K, n_iter=n_iter, seed=seed)
    M = _reconstruct(W, H)
    return _eb_posterior(C, M, alpha)


# --------------------------- MCV self-calibration ----------------------------
GRID_K = [10, 20, 40, 70]
GRID_ALPHA = [0.5, 1.0, 2.0, 4.0, 8.0, 1e9]  # 1e9 ~ pure low-rank templates


def poisson_eb_denoise(Xtr, n_mcv=2, base_frac=0.9, seed=0, n_iter=60,
                       grid_K=None, grid_alpha=None, verbose=False, return_params=False):
    grid_K = grid_K or GRID_K
    grid_alpha = grid_alpha or GRID_ALPHA
    folds = []
    for s in range(n_mcv):
        A, Bv = resplit(Xtr, base_frac, seed + 1 + s)
        folds.append((A.tocsr(), Bv, float(A.sum())))

    # reference (raw counts) to combine the two metrics scale-free
    ref_p = np.mean([abs(metric_poisson(Bv, A.toarray(), vs)) for A, Bv, vs in folds]) or 1.0
    ref_m = np.mean([metric_mse(Bv, A.toarray()) for A, Bv, vs in folds]) or 1.0

    best, best_params = np.inf, None
    for K in grid_K:
        # fit factorization once per K per fold; sweep alpha cheaply on the reconstruction
        recons = [(A, Bv, vs, _reconstruct(*poisson_nmf(A, K, n_iter=n_iter, seed=seed)))
                  for A, Bv, vs in folds]
        for alpha in grid_alpha:
            pp, mm = [], []
            for A, Bv, vs, M in recons:
                lam = _eb_posterior(A, M, alpha)
                pp.append(metric_poisson(Bv, lam, vs)); mm.append(metric_mse(Bv, lam))
            obj = 0.5 * (np.mean(pp) / ref_p) + 0.5 * (np.mean(mm) / ref_m)
            if obj < best:
                best, best_params = obj, dict(K=K, alpha=alpha)
                if verbose:
                    print(f"    K={K} alpha={alpha:g} -> {obj:.5f}", flush=True)
    if verbose:
        print("   chosen:", best_params, "obj=%.5f" % best, flush=True)
    den = denoise(Xtr, best_params["K"], best_params["alpha"], n_iter=n_iter, seed=seed)
    return (den, best_params) if return_params else den
