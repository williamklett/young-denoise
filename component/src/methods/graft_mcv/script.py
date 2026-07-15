import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

## VIASH START
par = {
    "input_train": "resources_test/task_denoising/cxg_immune_cell_atlas/train.h5ad",
    "output": "output_graft_mcv.h5ad",
    "n_mcv": 2,
    "npca": 20,
}
meta = {"name": "graft_mcv"}
## VIASH END


# ------------------------------------------------------------------ primitives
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


def _markov(Y, k, decay, npca):
    n = Y.shape[0]
    k = min(k, n - 1)
    nc = min(npca, min(Y.shape) - 1)
    Z = PCA(n_components=nc, random_state=0).fit_transform(Y) if nc >= 2 else Y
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


def _denoise(X, *, transform, k, t, decay, rank, w, npca):
    Xn, lib, target = _normalize(X)
    Y = _tf(Xn, transform)
    if w > 0 and t > 0:
        P = _markov(Y, k, decay, npca)
        L = Y.copy()
        for _ in range(t):
            L = (P @ L).astype(np.float32)
    else:
        L = Y.copy()
    if w < 1:
        G = _lowrank(Y, rank)
        L = np.float32(w) * L + np.float32(1 - w) * G
    return _blend_to_count(L, transform, lib, target)


# ------------------------------------------------------ molecular cross-validation
def _split_molecules(umis, frac, rs):
    x = rs.binomial(umis, frac)
    return x, umis - x


def _resplit(counts, frac, seed):
    rs = np.random.RandomState(seed)
    c = counts.tocsr().copy(); c.data = np.round(c.data).astype(int)
    a, b = _split_molecules(c.data, frac, rs)
    A = c.copy(); A.data = a; A.eliminate_zeros()
    B = c.copy(); B.data = b; B.eliminate_zeros()
    return A, B


def _metric_poisson(test_counts, den, val_sum):
    test = test_counts.toarray() if sp.issparse(test_counts) else np.asarray(test_counts)
    den = np.asarray(den, float) * (test.sum() / val_sum)
    return float((test - den * np.log(test + 1e-6)).mean())


def _metric_mse(test_counts, den):
    import scanpy as sc
    a = ad.AnnData(X=(test_counts.copy() if sp.issparse(test_counts) else np.asarray(test_counts)))
    b = ad.AnnData(X=np.asarray(den, float))
    for x in (a, b):
        sc.pp.normalize_total(x, target_sum=10000); sc.pp.log1p(x)
    A = a.X.toarray() if sp.issparse(a.X) else a.X
    Bm = b.X.toarray() if sp.issparse(b.X) else b.X
    return float(((A - Bm) ** 2).mean())


class _Fold:
    def __init__(self, A, Bval, val_sum, grid, npca):
        self.Bval = Bval; self.val_sum = val_sum
        Xn, self.lib, self.target = _normalize(A)
        self.Y = {tf: _tf(Xn, tf) for tf in grid["transform"]}
        self.P = {}; self.G = {}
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
            L = np.float32(p["w"]) * L + np.float32(1 - p["w"]) * self.G[(tf, p["rank"])]
        X = _blend_to_count(L, tf, self.lib, self.target)
        return _metric_poisson(self.Bval, X, self.val_sum), _metric_mse(self.Bval, X)


GRID = dict(transform=["sqrt", "log"], t=[1, 2, 3, 4, 6], k=[5, 10, 20],
            decay=[1, 2], rank=[10, 30], w=[1.0, 0.85, 0.7, 0.5])


def young_denoise(counts, n_mcv=2, npca=20, seed=0):
    grid = GRID
    folds = []
    for s in range(n_mcv):
        A, Bv = _resplit(counts, 0.9, seed + 1 + s)
        folds.append(_Fold(A, Bv, float(A.sum()), grid, npca))

    ps, ms = [], []
    for f in folds:
        p, m = f.score(dict(transform="sqrt", t=0, k=grid["k"][0], decay=1, rank=grid["rank"][0], w=1.0))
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
    for _pass in range(2):
        improved = False
        for axis in ["w", "t", "transform", "k", "decay", "rank"]:
            for val in grid[axis]:
                if params[axis] == val:
                    continue
                trial = dict(params); trial[axis] = val
                sc = obj(trial)
                if sc < best - 1e-9:
                    best, params, improved = sc, trial, True
        if not improved:
            break
    print(">> MCV-selected params:", params, flush=True)
    return _denoise(counts, npca=npca, **params)


# ------------------------------------------------------------------------- main
print(">> Load input", flush=True)
input_train = ad.read_h5ad(par["input_train"])
counts = input_train.layers["counts"].tocsr().astype(np.float32)

print(">> Run GraftMCV denoiser", flush=True)
denoised = young_denoise(counts, n_mcv=par.get("n_mcv", 2), npca=par.get("npca", 20))

print(">> Store output", flush=True)
output = ad.AnnData(
    layers={"denoised": denoised},
    obs=input_train.obs[[]],
    var=input_train.var[[]],
    uns={"dataset_id": input_train.uns["dataset_id"], "method_id": meta["name"]},
)
output.write_h5ad(par["output"], compression="gzip")
print(">> Done", flush=True)
