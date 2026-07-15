"""Head-to-head on the FULL benchmark datasets (fixed cell subsample for 8GB RAM).

OpenProblems metrics are per-cell means, so a fixed random cell subsample is an
unbiased (slightly noisier) estimate of the full score; both methods see the
identical subsample -> a fair ranking + overall-scaled-score leaderboard.
"""
import sys, time
sys.path.insert(0, "src")
import numpy as np
import anndata as ad
import harness as H, baselines as B, young as Y

ROOT = "/Users/williamklett/Desktop/young-denoise/data/full"
DATASETS = ["immune_cell_atlas", "mouse_pancreas_atlas"]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000


def load_sub(ds, n_cells, seed=0):
    tr = ad.read_h5ad(f"{ROOT}/{ds}/train.h5ad")
    te = ad.read_h5ad(f"{ROOT}/{ds}/test.h5ad")
    Xtr = tr.layers["counts"].tocsr().astype(np.float32)
    Xte = te.layers["counts"].tocsr().astype(np.float32)
    rs = np.random.RandomState(seed)
    idx = rs.choice(Xtr.shape[0], size=min(n_cells, Xtr.shape[0]), replace=False)
    Xtr, Xte = Xtr[idx], Xte[idx]
    keep = np.asarray(Xtr.sum(0)).ravel() > 0
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    return Xtr, Xte, float(Xtr.sum())


def main():
    print(f"# FULL-DATA head-to-head | subsample n={N} cells\n", flush=True)
    raw = {}
    methods = ["no_denoising", "perfect_denoising", "magic", "young"]
    for ds in DATASETS:
        Xtr, Xte, tsum = load_sub(ds, N)
        print(f"== {ds}  train={Xtr.shape} ==", flush=True)

        raw[(ds, "no_denoising")] = _score(Xte, B.no_denoising(Xtr), tsum)
        raw[(ds, "perfect_denoising")] = _score(Xte, Xte.toarray(), tsum)

        t0 = time.time()
        mden = B.magic(Xtr, norm="sqrt", t=3)
        raw[(ds, "magic")] = _score(Xte, mden, tsum); del mden
        print(f"  MAGIC  mse={raw[(ds,'magic')]['mse']:.5f}  "
              f"poisson={raw[(ds,'magic')]['poisson']:.5f}  [{time.time()-t0:.0f}s]", flush=True)

        t0 = time.time()
        yden, params = Y.young_denoise(Xtr, n_mcv=2, verbose=True, return_params=True)
        raw[(ds, "young")] = _score(Xte, yden, tsum); del yden
        r = raw[(ds, "young")]; m = raw[(ds, "magic")]
        print(f"  YOUNG  mse={r['mse']:.5f} ({'WIN' if r['mse']<m['mse'] else 'lose'})  "
              f"poisson={r['poisson']:.5f} ({'WIN' if r['poisson']<m['poisson'] else 'lose'})  "
              f"[{time.time()-t0:.0f}s]\n", flush=True)

    # overall scaled score (per dataset+metric: no_denoising=0, perfect=1), averaged
    scaled = {mn: [] for mn in methods}
    for ds in DATASETS:
        for metric in ("mse", "poisson"):
            lo = raw[(ds, "no_denoising")][metric]; hi = raw[(ds, "perfect_denoising")][metric]
            for mn in methods:
                v = raw[(ds, mn)][metric]
                scaled[mn].append((lo - v) / (lo - hi) if lo != hi else 0.0)
    print("# OVERALL SCALED SCORE (higher=better):")
    for mn, s in sorted(((mn, float(np.mean(v))) for mn, v in scaled.items()), key=lambda x: -x[1]):
        print(f"  {mn:18} {s:.4f}", flush=True)


def _score(Xte, den, tsum):
    den = np.asarray(den, float); den[den < 0] = 0
    return dict(mse=H.metric_mse(Xte, den), poisson=H.metric_poisson(Xte, den, tsum))


if __name__ == "__main__":
    main()
