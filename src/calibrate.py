"""Post-hoc calibration analysis for BRIGHT zero-shot U-Net outputs (leave-one-event-out).

Input : <results>/<event>_samples.npz written by run_event.py
        (probs float16 [N,4], labels int8, weights float32, image int32, image_ids)
Method: for each target event e, calibrators are fitted on the predictions for all OTHER events.
        Every one of those predictions comes from a checkpoint that never saw that event, so the
        fitting data is genuinely out-of-sample, and e's labels are never used.
Metrics (pixel-level, weighted so they equal full-pixel statistics):
        top-label ECE (15 equal-width bins), class-wise ECE per class (15 equal-mass bins),
        signed class bias (mean predicted prob - true frequency), "damage" (damaged+destroyed)
        ECE, Brier score, NLL. Uncertainty: bootstrap over IMAGES within each event.
Note  : probabilities were stored as float16, so values closer than ~5e-4 to 1 are quantised.
"""
import os, sys, json, argparse, time
import numpy as np
from scipy.optimize import minimize

K = 4
CLASSES = ["background", "intact", "damaged", "destroyed"]
EQ_BINS, EM_BINS = 15, 15
EPS = 1e-6


# ------------------------------------------------------------------ data
def load_event(results, ev):
    d = np.load(os.path.join(results, f"{ev}_samples.npz"))
    return dict(p=d["probs"].astype(np.float32), y=d["labels"].astype(np.int64),
                w=d["weights"].astype(np.float64), img=d["image"].astype(np.int64))


def thin_for_fit(d, n_per_class, rng):
    """Subsample rows per class, rescaling weights so class totals are preserved; total weight -> 1."""
    keep = []
    for c in range(K):
        idx = np.flatnonzero(d["y"] == c)
        if idx.size:
            take = idx if idx.size <= n_per_class else rng.choice(idx, n_per_class, replace=False)
            keep.append((take, idx.size / take.size))
    rows = np.concatenate([t for t, _ in keep])
    scale = np.concatenate([np.full(t.size, s) for t, s in keep])
    w = d["w"][rows] * scale
    return d["p"][rows], d["y"][rows], w / w.sum()


# ------------------------------------------------------------------ calibrators (act on log-probabilities)
def logits(p):
    return np.log(np.clip(p, EPS, 1.0))

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

class Calibrator:
    """kind: identity | temperature (1 param) | classwise (K scales) | vector (K scales + K biases)"""
    def __init__(self, kind):
        self.kind, self.s, self.b = kind, np.ones(K), np.zeros(K)

    def apply(self, p):
        return p if self.kind == "identity" else softmax(logits(p) * self.s + self.b)

    def fit(self, p, y, w):
        if self.kind == "identity":
            return self
        z, Y = logits(p), np.eye(K)[y]
        def unpack(t):
            if self.kind == "temperature": return np.full(K, t[0]), np.zeros(K)
            if self.kind == "classwise":   return t[:K], np.zeros(K)
            return t[:K], t[K:]
        def f(t):
            s, b = unpack(t); q = softmax(z * s + b)
            nll = -(w * np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1))).sum()
            g = w[:, None] * (q - Y)                       # d nll / d (logit_k)
            gs, gb = (g * z).sum(0), g.sum(0)
            if self.kind == "temperature": grad = np.array([gs.sum()])
            elif self.kind == "classwise": grad = gs
            else: grad = np.concatenate([gs, gb])
            return nll, grad
        t0 = {"temperature": [1.0], "classwise": [1.0] * K, "vector": [1.0] * K + [0.0] * K}[self.kind]
        r = minimize(f, np.array(t0), jac=True, method="L-BFGS-B")
        self.s, self.b = unpack(r.x)
        return self

    def params(self):
        return {"scale": self.s.tolist(), "bias": self.b.tolist()}


# ------------------------------------------------------------------ metric statistics (per image, so bootstrap is cheap)
def wquantile_edges(x, w, nb):
    o = np.argsort(x); cw = np.cumsum(w[o]); cw /= cw[-1]
    e = np.interp(np.linspace(0, 1, nb + 1)[1:-1], cw, x[o])
    return np.unique(np.concatenate([[-np.inf], e, [np.inf]]))

def binned(img, n_img, bin_idx, nb, w, a, b):
    """per image & bin: sum w, sum w*a, sum w*b  -> (n_img, nb, 3)"""
    out = np.zeros((n_img, nb, 3)); flat = img * nb + bin_idx
    for j, v in enumerate((w, w * a, w * b)):
        out[..., j] = np.bincount(flat, weights=v, minlength=n_img * nb).reshape(n_img, nb)
    return out

def image_stats(p, y, w, img, n_img):
    """Everything needed for all metrics, summed per image."""
    conf, pred = p.max(1), p.argmax(1)
    S = {}
    S["top"] = binned(img, n_img, np.minimum((conf * EQ_BINS).astype(int), EQ_BINS - 1), EQ_BINS, w, conf, (pred == y).astype(float))
    cw = []
    for k in range(K):
        e = wquantile_edges(p[:, k].astype(np.float64), w, EM_BINS)
        bi = np.clip(np.searchsorted(e, p[:, k], side="right") - 1, 0, len(e) - 2)
        a = np.zeros((n_img, EM_BINS, 3)); a[:, :len(e) - 1] = binned(img, n_img, bi, len(e) - 1, w, p[:, k], (y == k).astype(float))
        cw.append(a)
    S["cls"] = np.stack(cw, 1)                                   # (n_img, K, bins, 3)
    pd, od = p[:, 2] + p[:, 3], np.isin(y, (2, 3)).astype(float)
    e = wquantile_edges(pd.astype(np.float64), w, EM_BINS); bi = np.clip(np.searchsorted(e, pd, side="right") - 1, 0, len(e) - 2)
    a = np.zeros((n_img, EM_BINS, 3)); a[:, :len(e) - 1] = binned(img, n_img, bi, len(e) - 1, w, pd, od); S["dmg"] = a
    onehot = np.eye(K)[y]
    sc = np.zeros((n_img, 3))
    sc[:, 0] = np.bincount(img, weights=w, minlength=n_img)
    sc[:, 1] = np.bincount(img, weights=w * ((p - onehot) ** 2).sum(1), minlength=n_img)
    sc[:, 2] = np.bincount(img, weights=w * -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)), minlength=n_img)
    S["sc"] = sc
    return S

def metrics(S, sel):
    """Metrics for the image multiset `sel`."""
    top = S["top"][sel].sum(0); cls = S["cls"][sel].sum(0); dmg = S["dmg"][sel].sum(0); sc = S["sc"][sel].sum(0)
    W = sc[0]
    m = {"ece": np.abs(top[:, 1] - top[:, 2]).sum() / W,
         "ece_damage_combined": np.abs(dmg[:, 1] - dmg[:, 2]).sum() / dmg[:, 0].sum(),
         "brier": sc[1] / W, "nll": sc[2] / W}
    for k in range(K):
        wk = cls[k, :, 0].sum()
        m[f"cwece_{CLASSES[k]}"] = np.abs(cls[k, :, 1] - cls[k, :, 2]).sum() / wk
        m[f"bias_{CLASSES[k]}"] = (cls[k, :, 1] - cls[k, :, 2]).sum() / wk      # mean pred prob - true freq
    m["cwece_mean"] = float(np.mean([m[f"cwece_{c}"] for c in CLASSES]))
    return m


# ------------------------------------------------------------------ experiment
KINDS = ["identity", "temperature", "classwise", "vector"]

def run(results, out, events, boot=200, fit_per_class=25000, seed=0):
    rng = np.random.default_rng(seed); os.makedirs(out, exist_ok=True)
    data = {e: load_event(results, e) for e in events}
    fit = {e: thin_for_fit(data[e], fit_per_class, rng) for e in events}
    stats, params, rows = {}, {}, []
    for e in events:
        others = [o for o in events if o != e]
        P = np.concatenate([fit[o][0] for o in others]); Y = np.concatenate([fit[o][1] for o in others])
        W = np.concatenate([fit[o][2] for o in others])           # each other event carries equal total weight
        d = data[e]; n_img = d["img"].max() + 1
        for kind in KINDS:
            cal = Calibrator(kind).fit(P, Y, W); params[f"{e}|{kind}"] = cal.params()
            stats[(e, kind)] = image_stats(cal.apply(d["p"]), d["y"], d["w"], d["img"], n_img)
        print(f"{e}: fitted on {len(others)} other events ({len(Y):,} rows), evaluated on {n_img} images")
    # bootstrap draws shared across variants so differences are paired
    n_img = {e: stats[(e, "identity")]["sc"].shape[0] for e in events}
    draws = [{e: rng.integers(0, n_img[e], n_img[e]) for e in events} for _ in range(boot)]
    names = list(metrics(stats[(events[0], "identity")], np.arange(n_img[events[0]])).keys())
    res = {}
    for kind in KINDS:
        for e in events:
            pt = metrics(stats[(e, kind)], np.arange(n_img[e]))
            bs = [metrics(stats[(e, kind)], dr[e]) for dr in draws]
            res[(e, kind)] = {m: (pt[m], *np.percentile([b[m] for b in bs], [2.5, 97.5])) for m in names}
        # macro-average over events (each event equal weight), same draws
        pts = [metrics(stats[(e, kind)], np.arange(n_img[e])) for e in events]
        bsm = [{m: np.mean([metrics(stats[(e, kind)], dr[e])[m] for e in events]) for m in names} for dr in draws]
        res[("MACRO", kind)] = {m: (float(np.mean([p[m] for p in pts])), *np.percentile([b[m] for b in bsm], [2.5, 97.5])) for m in names}
    with open(os.path.join(out, "calibration_results.csv"), "w") as f:
        f.write("event,method,metric,value,ci_lo,ci_hi\n")
        for (e, kind), r in res.items():
            for m, (v, lo, hi) in r.items(): f.write(f"{e},{kind},{m},{v:.6g},{lo:.6g},{hi:.6g}\n")
    json.dump(params, open(os.path.join(out, "calibrator_params.json"), "w"), indent=1)
    return res, stats, data


def print_macro(res):
    ms = ["ece", "cwece_mean", "cwece_damaged", "cwece_destroyed", "ece_damage_combined", "brier", "nll"]
    print("\nMACRO over events (value [95% CI over images])")
    print(f"{'method':12s}" + "".join(f"{m:>26s}" for m in ms))
    for kind in KINDS:
        r = res[("MACRO", kind)]
        print(f"{kind:12s}" + "".join(f"{r[m][0]:9.4f} [{r[m][1]:.4f},{r[m][2]:.4f}]" for m in ms))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--events", nargs="*")
    a = ap.parse_args()
    ev = a.events or sorted(os.path.basename(f)[:-len("_samples.npz")] for f in os.listdir(a.results) if f.endswith("_samples.npz"))
    t0 = time.time(); res, _, _ = run(a.results, a.out, ev, a.boot); print_macro(res); print(f"\n{time.time()-t0:.0f}s")
