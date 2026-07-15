"""Exact replica of the OpenProblems task_denoising metrics + split, plus a
runner to evaluate any denoiser fn on the local datasets.

A denoiser is a function f(train_counts_csr) -> denoised_dense (float, same shape).
It only ever sees the train counts (never test).
"""
import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import sklearn.metrics


# ----------------------------- exact metrics -----------------------------
def _norm_log(M):
    """Pure-numpy equivalent of scanpy normalize_total(target_sum=1e4)+log1p."""
    M = M.toarray() if sp.issparse(M) else np.asarray(M, dtype=np.float64)
    M = M.astype(np.float64, copy=True)
    row = M.sum(1, keepdims=True)
    row[row == 0] = 1.0
    M *= (10000.0 / row)
    np.log1p(M, out=M)
    return M


def metric_mse(test_counts, denoised, _exact=False):
    """Replica of src/metrics/mse/script.py (fast numpy path; _exact uses scanpy)."""
    if _exact:
        test_data = ad.AnnData(X=test_counts.copy())
        den = ad.AnnData(X=np.asarray(denoised).copy())
        for x in (test_data, den):
            sc.pp.normalize_total(x, target_sum=10000); sc.pp.log1p(x)
        a = test_data.X.toarray() if sp.issparse(test_data.X) else np.asarray(test_data.X)
        b = den.X.toarray() if sp.issparse(den.X) else np.asarray(den.X)
        return sklearn.metrics.mean_squared_error(a, b)
    a = _norm_log(test_counts); b = _norm_log(denoised)
    return float(np.mean((a - b) ** 2))


def metric_poisson(test_counts, denoised, train_sum):
    """Replica of src/metrics/poisson/script.py."""
    test_data = test_counts.toarray() if sp.issparse(test_counts) else np.asarray(test_counts)
    den = np.asarray(denoised, dtype=float)
    initial_sum = train_sum
    target_sum = test_data.sum()
    den = den * target_sum / initial_sum
    # poisson_nll_loss(y_pred=test_data, y_true=den) = (y_pred - y_true*log(y_pred+1e-6)).mean()
    return float((test_data - den * np.log(test_data + 1e-6)).mean())


# ----------------------------- molecular split -----------------------------
def split_molecules(umis, data_split, overlap_factor=0.0, random_state=None):
    """Replica of process_dataset helper.split_molecules."""
    if random_state is None:
        random_state = np.random.RandomState()
    umis_X_disjoint = random_state.binomial(umis, data_split - overlap_factor)
    umis_Y_disjoint = random_state.binomial(
        umis - umis_X_disjoint, (1 - data_split) / (1 - data_split + overlap_factor)
    )
    overlap = umis - umis_X_disjoint - umis_Y_disjoint
    return umis_X_disjoint + overlap, umis_Y_disjoint + overlap


def resplit(counts_csr, frac, seed):
    """Split an integer count matrix into two independent thinnings (for internal MCV)."""
    rs = np.random.RandomState(seed)
    c = counts_csr.tocsr().copy()
    c.data = np.round(c.data).astype(int)
    a, b = split_molecules(c.data, frac, 0.0, rs)
    A = c.copy(); A.data = a; A.eliminate_zeros()
    B = c.copy(); B.data = b; B.eliminate_zeros()
    return A, B


# ----------------------------- data + runner -----------------------------
DATASETS = ["cxg_immune_cell_atlas", "cxg_mouse_pancreas_atlas"]


def load(ds, root="data"):
    tr = ad.read_h5ad(f"{root}/{ds}/train.h5ad")
    te = ad.read_h5ad(f"{root}/{ds}/test.h5ad")
    Xtr = tr.layers["counts"].tocsr().astype(float)
    Xte = te.layers["counts"].tocsr().astype(float)
    train_sum = float(te.uns["train_sum"])
    return Xtr, Xte, train_sum


def evaluate(denoiser, datasets=DATASETS, root="data", verbose=True):
    out = {}
    for ds in datasets:
        Xtr, Xte, train_sum = load(ds, root)
        den = denoiser(Xtr)
        den = np.asarray(den, dtype=float)
        den[den < 0] = 0
        mse = metric_mse(Xte, den, )
        poi = metric_poisson(Xte, den, train_sum)
        out[ds] = {"mse": mse, "poisson": poi}
        if verbose:
            print(f"  {ds:26} mse={mse:.5f}  poisson={poi:.5f}")
    return out
