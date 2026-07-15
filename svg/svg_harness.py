"""SVG task: exact Kendall-tau metric + scoring harness + baselines + Young method."""
import numpy as np
import scipy.sparse as sp
import anndata as ad
import pandas as pd
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

DATA = "/Users/williamklett/Desktop/young-denoise/svg/data/simulated_dataset.h5ad"


def load():
    a = ad.read_h5ad(DATA)
    counts = a.layers["counts"].tocsc().astype(np.float32) if sp.issparse(a.layers["counts"]) else np.asarray(a.layers["counts"])
    xy = np.asarray(a.obsm["spatial"], np.float32)
    var = a.var.copy()
    return a, counts, xy, var


def kendall_metric(var, pred):
    """Exact replica: Kendall-tau(pred, true) grouped by orig_feature_name, averaged."""
    df = var[["orig_feature_name", "true_spatial_var_score"]].copy()
    df["pred"] = np.asarray(pred, float)
    taus = df.groupby("orig_feature_name", observed=True).apply(
        lambda x: x["pred"].corr(x["true_spatial_var_score"], method="kendall"))
    return float(np.nanmean(taus.values))


# ---------------------------- baselines ----------------------------
def score_moran(counts, xy, k=6):
    """Moran's I per feature on a kNN spatial graph (normalized expression)."""
    n = xy.shape[0]
    W = kneighbors_graph(xy, k, mode="connectivity", include_self=False)
    W = ((W + W.T) > 0).astype(np.float32)
    Wsum = W.sum()
    X = _lognorm(counts)                       # n x g
    Xc = X - X.mean(0, keepdims=True)
    num = (Xc * (W @ Xc)).sum(0)               # per-gene numerator
    den = (Xc ** 2).sum(0) + 1e-12
    return (n / Wsum) * num / den


def score_variance(counts, xy):
    X = _lognorm(counts)
    return X.var(0)


# ---------------------------- Young: coupled shared-domain Poisson LR ----------------------------
def _lognorm(counts):
    C = counts.toarray() if sp.issparse(counts) else np.asarray(counts, np.float32)
    C = C.astype(np.float32)
    lib = C.sum(1, keepdims=True); lib[lib == 0] = 1
    return np.log1p(C / lib * np.median(lib))


def infer_domains(counts, xy, K=12, smooth_k=8, seed=0):
    """Shared latent spatial domains: spatially-smoothed expression -> KMeans labels.
    (The 'parental haplotypes' shared across all genes.)"""
    X = _lognorm(counts)
    Z = PCA(n_components=min(30, min(X.shape) - 1), random_state=seed).fit_transform(X)
    # spatial smoothing of the embedding = HMRF-lite (encourage spatially-coherent domains)
    W = kneighbors_graph(xy, smooth_k, mode="connectivity", include_self=True)
    W = W.multiply(1.0 / np.asarray(W.sum(1)))
    Zs = np.asarray(W @ Z)
    return KMeans(n_clusters=K, random_state=seed, n_init=5).fit_predict(Zs)


def score_young(counts, xy, K=12, seed=0, domains=None):
    """Per-gene Poisson likelihood-ratio: does a domain-varying rate beat a constant rate?
    Score = 2*(loglik_domain - loglik_constant), the evidence of spatial structure."""
    if domains is None:
        domains = infer_domains(counts, xy, K=K, seed=seed)
    C = counts.toarray() if sp.issparse(counts) else np.asarray(counts, np.float32)
    C = C.astype(np.float64)
    n, g = C.shape
    lib = C.sum(1); lib[lib == 0] = 1.0                       # per-spot library
    tot = C.sum(0)                                            # per-gene total counts
    # constant model: rate per spot = lib * (tot / lib_tot)
    lib_tot = lib.sum()
    lam0 = np.outer(lib, tot / lib_tot) + 1e-9               # n x g
    # domain model: within each domain d, rate proportional to lib, level = domain mean
    lam1 = np.zeros_like(lam0)
    for d in np.unique(domains):
        idx = np.where(domains == d)[0]
        libd = lib[idx].sum()
        rate = C[idx].sum(0) / libd                          # per-unit-lib rate in domain d
        lam1[idx] = np.outer(lib[idx], rate) + 1e-9
    # Poisson log-lik (drop factorial const): sum(C*log(lam) - lam)
    ll0 = (C * np.log(lam0) - lam0).sum(0)
    ll1 = (C * np.log(lam1) - lam1).sum(0)
    return 2.0 * (ll1 - ll0)                                  # per-gene LR statistic


def score_young_cv(counts, xy, K=24, seed=0, domains=None, n_rep=2, frac=0.5):
    """Held-out (molecular cross-validated) domain LR -- the thinning-aware Young score.
    Fit domain rates on a binomial thinning of each gene's counts, score the Poisson
    log-lik gain (domain vs constant) on the held-out thinning. Real spatial structure
    generalizes across the thinning; overfit structure does not -> complexity-robust."""
    if domains is None:
        domains = infer_domains(counts, xy, K=K, seed=seed)
    C = counts.toarray() if sp.issparse(counts) else np.asarray(counts, np.float32)
    C = C.astype(np.float64)
    n, g = C.shape
    dom_ids = np.unique(domains)
    # design matrix rows->domain (n x D) for fast pooling
    D = np.zeros((n, dom_ids.size), np.float64)
    for j, d in enumerate(dom_ids):
        D[domains == d, j] = 1.0
    out = np.zeros(g)
    for rep in range(n_rep):
        rng = np.random.RandomState(seed + rep)
        Ctr = rng.binomial(C.astype(np.int64), frac).astype(np.float64)
        Cte = C - Ctr
        libtr = Ctr.sum(1); libtr[libtr == 0] = 1.0
        libte = Cte.sum(1); libte[libte == 0] = 1.0
        # domain totals (train) : D^T Ctr (Dcount x g) and per-domain library (train)
        dom_cnt_tr = D.T @ Ctr                       # (Dn, g)
        dom_lib_tr = D.T @ libtr                     # (Dn,)
        rate_dom = dom_cnt_tr / (dom_lib_tr[:, None] + 1e-9)     # per-domain per-unit-lib rate
        lam1 = (D @ rate_dom) * libte[:, None] + 1e-9            # held-out domain rate (n x g)
        # constant model fit on train
        rate0 = Ctr.sum(0) / libtr.sum()
        lam0 = np.outer(libte, rate0) + 1e-9
        ll1 = (Cte * np.log(lam1) - lam1).sum(0)
        ll0 = (Cte * np.log(lam0) - lam0).sum(0)
        out += 2.0 * (ll1 - ll0)
    return out / n_rep


if __name__ == "__main__":
    a, counts, xy, var = load()
    print("shape", counts.shape, "| spots", xy.shape[0], "| features", counts.shape[1])
    doms = infer_domains(counts, xy, K=12)
    print("domains:", len(np.unique(doms)))
    for name, s in [
        ("variance", score_variance(counts, xy)),
        ("moran_i", score_moran(counts, xy)),
        ("young_LR(K=12)", score_young(counts, xy, domains=doms)),
    ]:
        print(f"  {name:16} kendall-tau = {kendall_metric(var, s):.4f}")
