"""Dissertation figures for the calibration experiments.

Uses outputs of run_event.py (samples), calibrate.py (csv + params json).
  fig_perclass_ece.png        macro class-wise ECE per method, with 95% image-bootstrap CI
  fig_per_event_change.png    change vs identity per event (left of 0 = better), 4 metrics
  fig_reliability_top.png     top-label reliability, identity vs temperature scaling (pooled over events)
  fig_reliability_class.png   class-wise reliability for damaged / destroyed (log axes), same two variants
Pooling for the reliability diagrams: every event carries equal total weight (like the macro average),
and each event's calibrated probabilities use the calibrator fitted on the OTHER events (params json).
Usage: python plots.py --results <samples dir> --calib <calibration dir with csv+json> --out <fig dir>
"""
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#33322f",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "white"})
COL = {"identity": "#8a8984", "temperature": "#2a78d6", "classwise": "#eb6834", "vector": "#1baf7a"}
INK, GRID = "#0b0b0b", "#e4e3df"
CLASSES = ["background", "intact", "damaged", "destroyed"]
EPS = 1e-6


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def apply_cal(p, par):
    s, b = np.array(par["scale"]), np.array(par["bias"])
    return softmax(np.log(np.clip(p, EPS, 1.0)) * s + b)


# ------------------------------------------------------------------ csv-based figures
def fig_perclass(macro, out):
    methods = [m for m in COL if m in set(macro.method)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    n = len(methods); width = 0.8 / n
    for i, m in enumerate(methods):
        r = macro[macro.method == m].set_index("metric")
        vals = [r.loc[f"cwece_{c}", "value"] for c in CLASSES]
        lo = [r.loc[f"cwece_{c}", "ci_lo"] for c in CLASSES]; hi = [r.loc[f"cwece_{c}", "ci_hi"] for c in CLASSES]
        x = np.arange(len(CLASSES)) + (i - (n - 1) / 2) * width
        ax.bar(x, vals, width * 0.92, color=COL[m], label=m, edgecolor="white", linewidth=1.5, zorder=2)
        ax.errorbar(x, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    ax.set_xticks(np.arange(len(CLASSES))); ax.set_xticklabels(CLASSES)
    ax.set_ylabel("class-wise ECE (macro over events)"); ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.set_title("Class-wise calibration error by method", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, ncol=n, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.text(0.01, 0.005, "Error bars: 95% bootstrap over images (not over events).", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, "fig_perclass_ece.png"), dpi=200); plt.close(fig)


def fig_per_event(ev, out):
    metrics = [("ece", "ECE (top-label)"), ("nll", "NLL"), ("cwece_damaged", "class-wise ECE, damaged"),
               ("cwece_destroyed", "class-wise ECE, destroyed")]
    wide = ev.pivot_table(index="event", columns=["metric", "method"], values="value")
    events = list(wide.index)[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.42 * len(events) + 2.2), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        ax.axvline(0, color=INK, lw=0.8, zorder=1)
        for meth in ("temperature", "classwise", "vector"):
            if (m, meth) not in wide.columns: continue
            d = (wide[(m, meth)] - wide[(m, "identity")]).reindex(events)
            ax.scatter(d.values, np.arange(len(events)), s=38, color=COL[meth], edgecolor="white", linewidth=1, label=meth, zorder=3)
        ax.set_yticks(np.arange(len(events))); ax.set_yticklabels(events)
        ax.set_title(title, fontsize=10, color=INK, loc="left"); ax.grid(axis="x", color=GRID, zorder=0)
        ax.set_xlabel("change vs identity  (left = better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out, "fig_per_event_change.png"), dpi=200); plt.close(fig)


# ------------------------------------------------------------------ reliability diagrams (need samples)
def load_pooled(results, params, events, kinds):
    """returns {kind: (p, y, w)} pooled over events with equal total weight per event."""
    out = {k: ([], [], []) for k in kinds}
    for e in events:
        d = np.load(os.path.join(results, f"{e}_samples.npz"))
        p, y, w = d["probs"].astype(np.float32), d["labels"].astype(int), d["weights"].astype(np.float64)
        w = w / w.sum() / len(events)
        for k in kinds:
            q = p if k == "identity" else apply_cal(p, params[f"{e}|{k}"])
            out[k][0].append(q); out[k][1].append(y); out[k][2].append(w)
    return {k: tuple(np.concatenate(v) for v in vs) for k, vs in out.items()}


def wedges(x, w, nb):
    o = np.argsort(x); cw = np.cumsum(w[o]); cw /= cw[-1]
    e = np.interp(np.linspace(0, 1, nb + 1)[1:-1], cw, x[o])
    return np.unique(np.concatenate([[-np.inf], e, [np.inf]]))

def curve(score, hit, w, edges):
    b = np.clip(np.searchsorted(edges, score, side="right") - 1, 0, len(edges) - 2)
    nb = len(edges) - 1
    sw = np.bincount(b, w, nb); ok = sw > 0
    return (np.bincount(b, w * score, nb)[ok] / sw[ok], np.bincount(b, w * hit, nb)[ok] / sw[ok], sw[ok])


def fig_reliability(pooled, out):
    kinds = [k for k in ("identity", "temperature") if k in pooled]
    # --- top-label, 15 equal-width bins
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(5.2, 5.8), gridspec_kw={"height_ratios": [4, 1]}, sharex=True)
    edges = np.linspace(0, 1, 16); edges[0], edges[-1] = -np.inf, np.inf
    ax.plot([0, 1], [0, 1], color=INK, lw=0.8, ls="--", label="perfect calibration")
    for k in kinds:
        p, y, w = pooled[k]; conf, hit = p.max(1), (p.argmax(1) == y).astype(float)
        c, a, s = curve(conf, hit, w, edges)
        ax.plot(c, a, "-o", ms=5, lw=1.6, color=COL[k], markeredgecolor="white", label=k)
        axh.bar(c + (0.012 if k == "temperature" else -0.012), s, width=0.02, color=COL[k], edgecolor="white")
    ax.set_ylabel("accuracy"); ax.set_xlim(0.2, 1.0); ax.set_ylim(0.2, 1.0); ax.grid(color=GRID)
    ax.legend(frameon=False, loc="upper left"); ax.set_title("Top-label reliability (pooled over events)", loc="left", color=INK, fontsize=11)
    axh.set_yscale("log"); axh.set_ylabel("pixel share"); axh.set_xlabel("confidence")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_reliability_top.png"), dpi=200); plt.close(fig)
    # --- class-wise for the rare classes, equal-mass bins, log axes
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, c in zip(axes, (2, 3)):
        edges = wedges(pooled["identity"][0][:, c].astype(np.float64), pooled["identity"][2], 15)
        lo = 1.0
        for k in kinds:
            p, y, w = pooled[k]
            e = edges if k == "identity" else wedges(p[:, c].astype(np.float64), w, 15)
            cf, fr, _ = curve(p[:, c].astype(np.float64), (y == c).astype(float), w, e)
            keep = (cf > 0) & (fr > 0); lo = min(lo, cf[keep].min(), fr[keep].min())
            ax.plot(cf[keep], fr[keep], "-o", ms=5, lw=1.6, color=COL[k], markeredgecolor="white", label=k)
        lim = (lo * 0.7, 1.0)
        ax.plot(lim, lim, color=INK, lw=0.8, ls="--", label="perfect calibration")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); ax.grid(color=GRID)
        ax.set_xlabel(f"mean predicted P({CLASSES[c]})"); ax.set_ylabel("observed frequency")
        ax.set_title(f"{CLASSES[c]}", loc="left", color=INK, fontsize=11)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Class-wise reliability, rare classes (equal-mass bins, log axes)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_reliability_class.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="dir with *_samples.npz")
    ap.add_argument("--calib", required=True, help="dir with calibration_results.csv and calibrator_params.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.calib, "calibration_results.csv"))
    macro, ev = df[df.event == "MACRO"], df[df.event != "MACRO"]
    fig_perclass(macro, a.out); fig_per_event(ev, a.out)
    params = json.load(open(os.path.join(a.calib, "calibrator_params.json")))
    events = sorted(ev.event.unique())
    fig_reliability(load_pooled(a.results, params, events, ["identity", "temperature"]), a.out)
    print("figures written to", a.out, sorted(f for f in os.listdir(a.out) if f.startswith("fig_")))


if __name__ == "__main__":
    main()
