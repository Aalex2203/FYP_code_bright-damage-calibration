"""Confident-miss AND confident-false-alarm analysis (the safety question, both directions).

  confident miss        : among pixels that are truly damaged / destroyed, the share predicted as
                          background or intact WITH top probability > --thr (default 0.9).
                          "No need to send help", said confidently, where help is needed.
  confident false alarm : among pixels that are truly intact (or intact/background), the share predicted
                          as damaged or destroyed WITH top probability > --thr.
                          "Send help here", said confidently, where it is not needed.
  recall / flag rate    : the same shares WITHOUT the confidence condition, for reference.
                          Temperature scaling never changes the predicted class, so these do not change
                          with calibration; only the confident shares can.

Groups: misses -> damaged, destroyed, dmg|destr ;  false alarms -> intact, bg|intact.
Variants: identity (raw predictions) and a calibrator from calibrator_params.json (default: temperature),
fitted leave-one-event-out by calibrate_eps.py / calibrate.py, so no target labels are used for fitting.
Shares are pixel-weighted (weights restore full-pixel proportions). CI: bootstrap over images.
Note: pixels, not buildings, and not real response decisions; call it a safety-relevant error rate.
Usage: python confident_miss.py --results <samples dir> --calib <dir with calibrator_params.json>
                                [--method temperature] [--thr 0.9] [--out table.csv]
"""
import os, json, argparse
import numpy as np

MISS_GROUPS = {"damaged": (2,), "destroyed": (3,), "dmg|destr": (2, 3)}
FA_GROUPS = {"intact": (1,), "bg|intact": (0, 1)}


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def calibrate(p, par, eps):
    return softmax(np.log(np.clip(p, eps, 1.0)) * np.array(par["scale"]) + np.array(par["bias"]))


def shares(p, y, w, img, n_img, thr):
    """per group: (per-image weight of the group, per-image weight with the confident event, per-image weight with the unconditional event)."""
    conf, pred = p.max(1), p.argmax(1)
    flagged = pred >= 2                                  # predicted damaged or destroyed
    out = {}
    for g, cls in MISS_GROUPS.items():                   # confident miss / recall
        m = np.isin(y, cls)
        miss = m & (~flagged) & (conf > thr); hit = m & flagged
        out[g] = tuple(np.bincount(img[s], weights=w[s], minlength=n_img) for s in (m, miss, hit))
    for g, cls in FA_GROUPS.items():                     # confident false alarm / flag rate
        m = np.isin(y, cls)
        fa = m & flagged & (conf > thr); fl = m & flagged
        out[g] = tuple(np.bincount(img[s], weights=w[s], minlength=n_img) for s in (m, fa, fl))
    return out


def ratio(num, den, sel):
    d = den[sel].sum()
    return np.nan if d == 0 else num[sel].sum() / d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--method", default="temperature"); ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--boot", type=int, default=200); ap.add_argument("--out")
    a = ap.parse_args()
    params = json.load(open(os.path.join(a.calib, "calibrator_params.json")))
    eps = params.get("_meta", {}).get("eps", 1e-6)
    evs = sorted(f[:-len("_samples.npz")] for f in os.listdir(a.results) if f.endswith("_samples.npz"))
    rng = np.random.default_rng(0)
    print(f"method={a.method}  confidence threshold={a.thr}  eps={eps:g}  events={len(evs)}")
    rows, macro = [], {}
    for e in evs:
        d = np.load(os.path.join(a.results, f"{e}_samples.npz"))
        p, y = d["probs"].astype(np.float32), d["labels"].astype(int)
        w, img = d["weights"].astype(np.float64), d["image"].astype(int)
        n_img = img.max() + 1
        variants = {"identity": p, a.method: calibrate(p, params[f"{e}|{a.method}"], eps)}
        draws = [rng.integers(0, n_img, n_img) for _ in range(a.boot)]
        allimg = np.arange(n_img)
        for v, q in variants.items():
            for g, (den, conf_num, any_num) in shares(q, y, w, img, n_img, a.thr).items():
                cm, an = ratio(conf_num, den, allimg), ratio(any_num, den, allimg)
                lo, hi = np.nanpercentile([ratio(conf_num, den, dr) for dr in draws], [2.5, 97.5])
                rows.append((e, v, g, cm, lo, hi, an))
                macro.setdefault((v, g), []).append((cm, an))

    def cell(e, v, g, k):
        return [x for x in rows if x[0] == e and x[1] == v and x[2] == g][0][k]

    m2 = a.method[:5]
    def table(title, groups, other):
        for g in groups:
            print(f"\n== {title.format(g=g, thr=a.thr)}  (lower is better) ==")
            print(f"{'event':22s}{'identity':>10s}{a.method:>13s}   {other+' (id)':>17s}{other+' ('+m2+')':>19s}")
            for e in evs:
                print(f"{e:22s}{cell(e,'identity',g,3):10.4f}{cell(e,a.method,g,3):13.4f}   "
                      f"{cell(e,'identity',g,6):17.4f}{cell(e,a.method,g,6):19.4f}")
            mi, mt = np.nanmean(macro[("identity", g)], 0), np.nanmean(macro[(a.method, g)], 0)
            print(f"{'MEAN over events':22s}{mi[0]:10.4f}{mt[0]:13.4f}   {mi[1]:17.4f}{mt[1]:19.4f}")

    print("\n######## CONFIDENT MISSES: truly damaged/destroyed pixels predicted background/intact ########")
    table("truly {g}: share predicted background/intact with confidence > {thr}", MISS_GROUPS, "recall")
    print("\n######## CONFIDENT FALSE ALARMS: truly intact pixels predicted damaged/destroyed ########")
    table("truly {g}: share predicted damaged/destroyed with confidence > {thr}", FA_GROUPS, "flag rate")
    if a.out:
        with open(a.out, "w") as f:
            f.write("event,variant,group,conf_share,ci_lo,ci_hi,unconditional_share\n")
            for r in rows: f.write(",".join([r[0], r[1], r[2]] + [f"{x:.6f}" for x in r[3:]]) + "\n")
        print("\nwritten", a.out)


if __name__ == "__main__":
    main()
