"""Baseline denoisers matching the OpenProblems reference implementations."""
import numpy as np
import scipy.sparse as sp
import scprep


def no_denoising(Xtr):
    return Xtr.toarray() if sp.issparse(Xtr) else np.asarray(Xtr)


def magic(Xtr, solver="exact", decay=1, t=3, norm="sqrt", genes="all_genes"):
    """Replica of src/methods/magic/script.py."""
    from magic import MAGIC
    if norm == "sqrt":
        norm_fn, denorm_fn = np.sqrt, np.square
    elif norm == "log":
        norm_fn, denorm_fn = np.log1p, np.expm1
    X = Xtr.copy()
    X, libsize = scprep.normalize.library_size_normalize(X, rescale=1, return_library_size=True)
    X = scprep.utils.matrix_transform(X, norm_fn)
    op = MAGIC(solver=solver, decay=decay, t=t, verbose=False)
    X = op.fit_transform(X, genes=genes)
    X = scprep.utils.matrix_transform(X, denorm_fn)
    X = scprep.utils.matrix_vector_elementwise_multiply(X, libsize, axis=0)
    return np.asarray(X)


def alra(Xtr, quantile=0.001):
    """Approximate ALRA: library-normalize, log, rank-k SVD, threshold negatives per gene."""
    X = Xtr.toarray().astype(float) if sp.issparse(Xtr) else np.asarray(Xtr, float)
    libsize = X.sum(1, keepdims=True); libsize[libsize == 0] = 1
    Xn = np.log1p(X / libsize)
    # choose rank via singular value spacing (simple heuristic)
    U, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    k = max(2, int(np.sum(s > (s[0] * 0.05))))
    A = (U[:, :k] * s[:k]) @ Vt[:k]
    # per-gene thresholding at the magnitude of the most-negative value
    for j in range(A.shape[1]):
        col = A[:, j]
        neg = col[col < 0]
        if neg.size:
            thr = -np.min(neg)
            col[col < thr] = 0
        A[:, j] = col
    A = np.expm1(A) * libsize
    A[A < 0] = 0
    return A
