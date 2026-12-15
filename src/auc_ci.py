"""Bootstrap confidence intervals for the building-only AUC (damage ranking among building pixels).

For each event, among pixels whose true class is a building (intact, damaged, destroyed), with the
model's probabilities renormalised over the building classes:
  dmg|bld : damaged-or-destroyed vs intact     score (p2+p3)/(p1+p2+p3)
  dam|bld : damaged vs the other building px   score p2/(p1+p2+p3)
  des|bld : destroyed vs the other building px score p3/(p1+p2+p3)
Resamples IMAGES with replacement (images are the independent units; pixels inside an image are not),
200 draws by default. An AUC whose 95% interval contains 0.5 is indistinguishable from chance for that
event. Intervals resample images only, so they say nothing about variation BETWEEN events; for that use
the per-event table itself (n events above / below / at chance).
Needs auc_check.py in the same folder (uses its weighted_auc).
Usage: python auc_ci.py --results <dir with *_samples.npz> [--boot 200] [--out auc_ci.csv]
"""
import os, argparse
import numpy as np
from auc_check import weighted_auc

NAMES = ["dmg|bld", "dam|bld", "des|bld"]


def bld_aucs(p, y, w):
    den = np.maximum(p[:, 1:].sum(1), 1e-12)
    return [weighted_auc((p[:, 2] + p[:, 3]) / den, np.isin(y, (2, 3)).astype(float), w),
            weighted_auc(p[:, 2] / den, (y == 2).astype(float), w),
            weighted_auc(p[:, 3] / den, (y == 3).astype(float), w)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    evs = sorted(f[:-len("_samples.npz")] for f in os.listdir(a.results) if f.endswith("_samples.npz"))
    rows = []
    print(f"building-only AUC, 95% bootstrap CI over images ({a.boot} draws).  '>' CI above 0.5, '<' CI below 0.5, '=' CI contains 0.5")
    print(f"{'event':22s}{'imgs':>6s}" + "".join(f"{n:>26s}" for n in NAMES))
    for e in evs:
        d = np.load(os.path.join(a.results, f"{e}_samples.npz"))
        p, y = d["probs"].astype(np.float64), d["labels"].astype(int)
        w, img = d["weights"].astype(np.float64), d["image"].astype(int)
        b = y > 0
        p, y, w, img = p[b], y[b], w[b], img[b]
        order = np.argsort(img, kind="stable"); uimg, start = np.unique(img[order], return_index=True)
        groups = np.split(order, start[1:])                       # row indices per image
        pt = bld_aucs(p, y, w)
        bs = []
        for _ in range(a.boot):
            pick = rng.integers(0, len(groups), len(groups))
            idx = np.concatenate([groups[i] for i in pick])
            bs.append(bld_aucs(p[idx], y[idx], w[idx]))
        lo, hi = np.nanpercentile(np.array(bs), [2.5, 97.5], axis=0)
        line = f"{e:22s}{len(groups):6d}"
        for k, n in enumerate(NAMES):
            flag = ">" if lo[k] > 0.5 else "<" if hi[k] < 0.5 else "="
            line += f"{pt[k]:10.3f} [{lo[k]:.3f},{hi[k]:.3f}] {flag}  "
            rows.append((e, n, pt[k], lo[k], hi[k], flag))
        print(line)
    print("\nevents with CI above / containing / below 0.5:")
    for n in NAMES:
        fl = [r[5] for r in rows if r[1] == n]
        v = [r[2] for r in rows if r[1] == n]
        print(f"  {n:8s} above {fl.count('>')}  contains {fl.count('=')}  below {fl.count('<')}   mean {np.nanmean(v):.3f}  median {np.nanmedian(v):.3f}")
    if a.out:
        with open(a.out, "w") as f:
            f.write("event,metric,auc,ci_lo,ci_hi,vs_chance\n")
            for r in rows: f.write(f"{r[0]},{r[1]},{r[2]:.5f},{r[3]:.5f},{r[4]:.5f},{r[5]}\n")
        print("written", a.out)


if __name__ == "__main__":
    main()
