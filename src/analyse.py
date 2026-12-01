"""Per-event and paired analysis of calibration_results.csv (written by calibrate.py).

Question answered: does each calibration method's POOLED (macro) gain hold event by event?

For every metric and every method m != identity it reports, over the events:
  - how many events improved (metric moved in the good direction)      -> "improved"
  - mean paired difference (m - identity) and a bootstrap 95% CI over EVENTS
  - exact two-sided sign test p-value on the number of improved events
For the bias metrics (signed mean predicted prob - true frequency) "improved" means |bias| got smaller.

Note: the image-level CIs inside calibration_results.csv ignore variation BETWEEN events; the CI
reported here resamples events, so it answers whether the gain generalises across disasters.
With only ~11 events the sign test has little power - report counts, not only p-values.

Outputs (in --out):
  per_event_wide.csv    event x (metric, method) values
  paired_summary.csv    one row per (metric, method): n_events, n_improved, mean_diff, ci_lo, ci_hi, p_sign
  bias_table.csv        signed class bias per event for every method
Usage: python analyse.py --csv <calibration_results.csv> --out <dir>
"""
import os, argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEY_METRICS = ["ece", "nll", "brier", "cwece_mean", "cwece_background", "cwece_intact",
               "cwece_damaged", "cwece_destroyed", "ece_damage_combined"]
BIAS_METRICS = ["bias_background", "bias_intact", "bias_damaged", "bias_destroyed"]
METHODS = ["identity", "temperature", "classwise", "vector"]


def load(csv):
    df = pd.read_csv(csv)
    macro = df[df.event == "MACRO"]
    ev = df[df.event != "MACRO"]
    return ev, macro


def paired_table(ev, rng, n_boot=10000):
    rows = []
    wide = ev.pivot_table(index="event", columns=["metric", "method"], values="value")
    events = list(wide.index)
    for metric in KEY_METRICS + BIAS_METRICS:
        if (metric, "identity") not in wide.columns:
            continue
        base = wide[(metric, "identity")].to_numpy()
        for m in METHODS[1:]:
            if (metric, m) not in wide.columns:
                continue
            v = wide[(metric, m)].to_numpy()
            if metric in BIAS_METRICS:      # smaller |bias| is better
                diff = np.abs(v) - np.abs(base)
            else:                           # smaller is better
                diff = v - base
            ok = ~np.isnan(diff); d = diff[ok]; n = d.size
            if n == 0:
                continue
            better = int((d < 0).sum()); worse = int((d > 0).sum())
            idx = rng.integers(0, n, (n_boot, n))
            bm = d[idx].mean(1)
            lo, hi = np.percentile(bm, [2.5, 97.5])
            k = better + worse
            p = binomtest(better, k, 0.5).pvalue if k > 0 else np.nan
            rows.append(dict(metric=metric, method=m, n_events=n, n_improved=better, n_worse=worse,
                             mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, p_sign=p,
                             note=("diff in |bias|" if metric in BIAS_METRICS else "diff in metric")))
    return pd.DataFrame(rows), wide, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    ev, macro = load(a.csv)
    summ, wide, events = paired_table(ev, rng)
    wide.to_csv(os.path.join(a.out, "per_event_wide.csv"))
    summ.to_csv(os.path.join(a.out, "paired_summary.csv"), index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"{len(events)} events: {', '.join(events)}\n")
    for metric in ["ece", "nll", "cwece_damaged", "cwece_destroyed"]:
        if (metric, "identity") not in wide.columns:
            continue
        print(f"== {metric} per event (lower is better) ==")
        t = pd.DataFrame({m: wide[(metric, m)] for m in METHODS if (metric, m) in wide.columns})
        print(t.round(4).to_string()); print()
    print("== Paired summary vs identity (event-level) ==")
    s = summ.copy()
    for c in ("mean_diff", "ci_lo", "ci_hi"):
        s[c] = s[c].map(lambda x: f"{x:+.4f}")
    s["p_sign"] = s["p_sign"].map(lambda x: f"{x:.3f}")
    s["improved"] = s["n_improved"].astype(str) + "/" + s["n_events"].astype(str)
    print(s[["metric", "method", "improved", "mean_diff", "ci_lo", "ci_hi", "p_sign"]].to_string(index=False))

    # signed class bias per event
    bias = ev[ev.metric.isin(BIAS_METRICS)].pivot_table(index=["method", "event"], columns="metric", values="value")
    bias.to_csv(os.path.join(a.out, "bias_table.csv"))
    print("\n== Signed class bias (mean predicted prob - true frequency); + = over-confident in that class ==")
    for m in ("identity", "temperature"):
        if m in bias.index.get_level_values(0):
            print(f"-- {m}"); print(bias.loc[m].round(4).to_string()); print()
    print(f"written to {a.out}: per_event_wide.csv, paired_summary.csv, bias_table.csv")


if __name__ == "__main__":
    main()
