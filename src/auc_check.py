"""Does the model carry ANY signal for the rare classes?  Weighted AUC per event.

Part 1 (all valid pixels): for each class k in {intact, damaged, destroyed, damaged-or-destroyed} the
weighted ROC-AUC of p_k as a score for 'pixel belongs to class k' (versus all other valid pixels).

Part 2 (building-only, added 6 Nov): splits the question in two.
  building  : is it a building at all?   score 1 - p_background, positives = y in {1,2,3}, negatives = background
  among building pixels only (y in {1,2,3}), score uses the model's own probabilities renormalised over
  the building classes, so background errors cannot inflate or hide damage ranking:
  dmg|bld   : damaged-or-destroyed vs intact      score (p2+p3)/(p1+p2+p3)
  dam|bld   : damaged vs the other building pixels score p2/(p1+p2+p3)
  des|bld   : destroyed vs the other building pixels score p3/(p1+p2+p3)
If the all-pixel AUC for damage is high but dmg|bld is much lower, most of the apparent damage signal
is just "this is a building", i.e. the damage ranking itself is weaker than Part 1 suggests.

AUC ~0.5 = no signal, post-hoc calibration or bias shifts cannot recover the class;
AUC clearly above 0.5 = signal exists, so bias adjustment can trade precision for recall.
Uses the stratified samples saved by run_event.py (weights restore full-pixel proportions).
Usage: python auc_check.py --results <dir with *_samples.npz> [--csv out.csv]
"""
import os, argparse, numpy as np

def weighted_auc(score, pos, w):
    """P(score_pos > score_neg) + 0.5 P(tie), with sample weights."""
    o = np.argsort(score, kind="mergesort"); s, p, ww = score[o], pos[o], w[o]
    # group ties
    _, start = np.unique(s, return_index=True)
    grp = np.zeros(len(s), np.int64); grp[start] = 1; grp = np.cumsum(grp) - 1
    wp = np.bincount(grp, weights=ww * p); wn = np.bincount(grp, weights=ww * (1 - p))
    cum_neg_below = np.cumsum(wn) - wn
    num = (wp * (cum_neg_below + 0.5 * wn)).sum()
    den = wp.sum() * wn.sum()
    return np.nan if den == 0 else num / den


def event_aucs(p, y, w):
    """dict of all AUCs for one event (p float64 [N,4], y int, w float64)."""
    out = {"intact": weighted_auc(p[:, 1], (y == 1).astype(float), w),
           "damaged": weighted_auc(p[:, 2], (y == 2).astype(float), w),
           "destroyed": weighted_auc(p[:, 3], (y == 3).astype(float), w),
           "dmg|destr": weighted_auc(p[:, 2] + p[:, 3], np.isin(y, (2, 3)).astype(float), w),
           "building": weighted_auc(1.0 - p[:, 0], (y > 0).astype(float), w)}
    b = y > 0
    pb, yb, wb = p[b], y[b], w[b]
    den = np.maximum(pb[:, 1:].sum(1), 1e-12)
    out["dmg|bld"] = weighted_auc((pb[:, 2] + pb[:, 3]) / den, np.isin(yb, (2, 3)).astype(float), wb)
    out["dam|bld"] = weighted_auc(pb[:, 2] / den, (yb == 2).astype(float), wb)
    out["des|bld"] = weighted_auc(pb[:, 3] / den, (yb == 3).astype(float), wb)
    return out


def print_table(title, names, rows, evs):
    print(f"\n{title}")
    print(f"{'event':22s}" + "".join(f"{n:>11s}" for n in names))
    for e, r in zip(evs, rows):
        print(f"{e:22s}" + "".join(f"{v:11.3f}" for v in r))
    print(f"{'MEAN over events':22s}" + "".join(f"{v:11.3f}" for v in np.nanmean(rows, 0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--csv")
    a = ap.parse_args()
    evs = sorted(f[:-len("_samples.npz")] for f in os.listdir(a.results) if f.endswith("_samples.npz"))
    res = []
    for e in evs:
        d = np.load(os.path.join(a.results, f"{e}_samples.npz"))
        res.append(event_aucs(d["probs"].astype(np.float64), d["labels"].astype(int), d["weights"].astype(np.float64)))
    n1 = ["intact", "damaged", "destroyed", "dmg|destr"]; n2 = ["building", "dmg|bld", "dam|bld", "des|bld"]
    print_table("Part 1: all valid pixels (class vs everything else)", n1, [[r[n] for n in n1] for r in res], evs)
    print_table("Part 2: building-only  (building = vs background; *|bld = among building pixels only)", n2, [[r[n] for n in n2] for r in res], evs)
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as f:
            w_ = csv.writer(f); w_.writerow(["event"] + n1 + n2)
            for e, r in zip(evs, res): w_.writerow([e] + [f"{r[n]:.5f}" for n in n1 + n2])
        print("\nwritten", a.csv)
