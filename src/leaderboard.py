"""Compute an OpenProblems-style overall score on the local (toy) datasets.

Each metric is min-max scaled per dataset between the negative control
(no_denoising -> 0) and the positive control (perfect_denoising -> 1); scores are
then averaged across metrics and datasets.  The method with the highest mean is SOTA
by the website's own aggregation.
"""
import sys; sys.path.insert(0, "src")
import numpy as np
import harness as H, baselines as B, young as Y


def perfect(Xtr, Xte):  # positive control: outputs the test counts (oracle)
    return Xte.toarray()


def run(root, datasets, methods):
    # raw[(ds, method)] = {mse, poisson}
    raw = {}
    for ds in datasets:
        Xtr, Xte, tsum = H.load(ds, root)
        for name, fn in methods.items():
            den = fn(Xtr, Xte) if name in ("perfect_denoising",) else fn(Xtr)
            den = np.asarray(den, float); den[den < 0] = 0
            raw[(ds, name)] = dict(mse=H.metric_mse(Xte, den),
                                   poisson=H.metric_poisson(Xte, den, tsum))
    # scale per dataset per metric between no_denoising(0) and perfect(1)
    scaled = {m: [] for m in methods}
    for ds in datasets:
        for metric in ("mse", "poisson"):
            lo = raw[(ds, "no_denoising")][metric]   # worst-ish (0)
            hi = raw[(ds, "perfect_denoising")][metric]  # best (1)
            for name in methods:
                v = raw[(ds, name)][metric]
                s = (lo - v) / (lo - hi) if (lo - hi) != 0 else 0.0  # lower v -> higher s
                scaled[name].append(s)
    overall = {name: float(np.mean(s)) for name, s in scaled.items()}
    return raw, overall


if __name__ == "__main__":
    ROOT = "/Users/williamklett/Desktop/young-denoise/data"
    methods = {
        "no_denoising": B.no_denoising,
        "perfect_denoising": perfect,
        "alra": B.alra,
        "magic_sqrt": lambda X: B.magic(X, norm="sqrt", t=3),
        "magic_sqrt_t2": lambda X: B.magic(X, norm="sqrt", t=2),
        "young": lambda X: Y.young_denoise(X, n_mcv=3),
    }
    raw, overall = run(ROOT, H.DATASETS, methods)
    print(f"{'method':16} {'immune_mse':>11} {'immune_poi':>11} {'panc_mse':>10} {'panc_poi':>10}")
    for name in methods:
        r1 = raw[("cxg_immune_cell_atlas", name)]; r2 = raw[("cxg_mouse_pancreas_atlas", name)]
        print(f"{name:16} {r1['mse']:>11.5f} {r1['poisson']:>11.5f} {r2['mse']:>10.5f} {r2['poisson']:>10.5f}")
    print("\n# OVERALL SCALED SCORE (higher=better, no_denoising=0, perfect=1):")
    for name, s in sorted(overall.items(), key=lambda x: -x[1]):
        print(f"  {name:16} {s:.4f}")
