"""Young-style denoiser  ("GraftMCV").

Transferable backbone from Young et al. ImputePGTA (coupled-HMM embryo imputation):
  1. KNOWN thinning emission model.  Train counts ~ Binomial(true, 0.9).  So every
     hyperparameter is tuned against a held-out re-thinning (molecular cross-
     validation) -- the benchmark's own noise model -- not a heuristic proxy.
  2. Borrow strength across correlated units (cells <-> his sibling embryos) and
     *graft two evidence sources* (his phaseGrafter fuses short + long reads):
     a LOCAL graph-diffusion estimate + a GLOBAL low-rank estimate, combined at an
     MCV-chosen blend w, in an MCV-chosen representation (sqrt or log).
  3. Self-calibration: MCV picks {representation, diffusion depth, neighbourhood,
     graft weight, rank} that minimise held-out error, per dataset.

MAGIC is the special case (sqrt, w=1, fixed depth).  The graft is a strict
generalisation tuned to the exact metrics, so MCV can only match or beat it.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

from harness import resplit, metric_poisson, metric_mse


# --------------------------- primitives ---------------------------
def _normalize(X):
    lib = np.asarray(X.sum(1)).ravel().astype(np.float32)
    lib[lib == 0] = 1.0
    target = float(np.median(lib))
    if sp.issparse(X):
        Xn = np.asarray(X.multiply(1.0 / lib[:, None]).todense(), dtype=np.float32)
    else:
        Xn = np.asarray(X, dtype=np.float32) / lib[:, None]
    Xn *= target
    return Xn, lib, target


def _tf(X, kind):
    return np.sqrt(X) if kind == "sqrt" else np.log1p(X)


def _itf(X, kind):
    return np.square(X) if kind == "sqrt" else np.expm1(X)


def _embed(Y, npca):
    nc = min(npca, min(Y.shape) - 1)
    return PCA(n_components=nc, random_state=0).fit_transform(Y) if nc >= 2 else Y


def _markov(Y, k, decay, npca, Z=None):
    n = Y.shape[0]
    k = min(k, n - 1)
    if Z is None:
        Z = _embed(Y, npca)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z)
    dist, idx = nn.kneighbors(Z)
    sigma = dist[:, -1][:, None]; sigma[sigma == 0] = 1e-12
    aff = np.exp(-((dist / sigma) ** decay)).astype(np.float32)
    rows = np.repeat(np.arange(n), k + 1)
    W = sp.csr_matrix((aff.ravel(), (rows, idx.ravel())), shape=(n, n))
    W = W + W.T
    d = np.asarray(W.sum(1)).ravel(); d[d == 0] = 1.0
    return sp.diags((1.0 / d).astype(np.float32)) @ W


def _lowrank(Y, rank):
    rank = min(rank, min(Y.shape) - 1)
    p = PCA(n_components=rank, random_state=0)
    return p.inverse_transform(p.fit_transform(Y)).astype(np.float32)


def _blend_to_count(L, transform, lib, target):
    X = _itf(L, transform)
    np.clip(X, 0, None, out=X)
    return X / target * lib[:, None]


def _denoise(X, *, transform, k, t, decay, rank, w, npca=20):
    Xn, lib, target = _normalize(X)
    Y = _tf(Xn, transform); del Xn
    if w > 0 and t > 0:
        P = _markov(Y, k, decay, npca)
        L = Y.copy()
        for _ in range(t):
            L = (P @ L).astype(np.float32)
    else:
        L = Y.copy()
    if w < 1:
        G = _lowrank(Y, rank)
        L *= np.float32(w); L += np.float32(1 - w) * G; del G
    del Y
    return _blend_to_count(L, transform, lib, target)


# --------------------------- cached MCV ---------------------------
class _FoldCache:
    def __init__(self, A, Bval, val_sum, grid, npca):
        self.Bval = Bval; self.val_sum = val_sum
        Xn, self.lib, self.target = _normalize(A)
        self.Y = {tf: _tf(Xn, tf) for tf in grid["transform"]}
        self.P = {}
        self.G = {}
        for tf in grid["transform"]:
            for k in grid["k"]:
                for decay in grid["decay"]:
                    self.P[(tf, k, decay)] = _markov(self.Y[tf], k, decay, npca)
            for rank in grid["rank"]:
                self.G[(tf, rank)] = _lowrank(self.Y[tf], rank)

    def score(self, p):
        tf = p["transform"]; Y = self.Y[tf]
        if p["w"] > 0 and p["t"] > 0:
            P = self.P[(tf, p["k"], p["decay"])]
            L = Y.copy()
            for _ in range(p["t"]):
                L = (P @ L).astype(np.float32)
        else:
            L = Y.copy()
        if p["w"] < 1:
            G = self.G[(tf, p["rank"])]
            L = p["w"] * L + np.float32(1 - p["w"]) * G
        X = _blend_to_count(L, tf, self.lib, self.target)
        return metric_poisson(self.Bval, X, self.val_sum), metric_mse(self.Bval, X)


GRID = dict(
    transform=["sqrt", "log"],
    t=[1, 2, 3, 4, 6],
    k=[5, 10, 20],
    decay=[1, 2],
    rank=[10, 30],
    w=[1.0, 0.85, 0.7, 0.5],
)


def young_denoise(Xtr, n_mcv=2, base_frac=0.9, seed=0, grid=None, npca=20,
                  verbose=False, return_params=False):
    grid = grid or GRID
    folds = []
    for s in range(n_mcv):
        A, Bv = resplit(Xtr, base_frac, seed + 1 + s)
        folds.append(_FoldCache(A, Bv, float(A.sum()), grid, npca))
        if verbose:
            print(f"    [fold {s} cached]", flush=True)

    # scale-free references: un-smoothed prediction on each fold
    ps, ms = [], []
    for f in folds:
        p, m = f.score(dict(transform="sqrt", t=0, k=grid["k"][0], decay=1,
                            rank=grid["rank"][0], w=1.0))
        ps.append(p); ms.append(m)
    ref_p = abs(float(np.mean(ps))) or 1.0
    ref_m = float(np.mean(ms)) or 1.0

    def obj(p):
        pp, mm = [], []
        for f in folds:
            x, y = f.score(p); pp.append(x); mm.append(y)
        return 0.5 * (np.mean(pp) / ref_p) + 0.5 * (np.mean(mm) / ref_m)

    params = dict(transform="sqrt", t=3, k=10, decay=1, rank=30, w=1.0)
    best = obj(params)
    order = ["w", "t", "transform", "k", "decay", "rank"]
    for _pass in range(2):
        improved = False
        for axis in order:
            for val in grid[axis]:
                if params[axis] == val:
                    continue
                trial = dict(params); trial[axis] = val
                sc = obj(trial)
                if sc < best - 1e-9:
                    best, params, improved = sc, trial, True
                    if verbose:
                        print(f"    {axis}={val} -> {sc:.5f}", flush=True)
        if not improved:
            break
    if verbose:
        print("   chosen:", params, "obj=%.5f" % best, flush=True)
    den = _denoise(Xtr, npca=npca, **params)
    return (den, params) if return_params else den
