import pandas as pd
df = pd.read_csv("calibration_results.csv")
order = ["identity", "temperature", "classwise", "vector"]

# Table 1: MACRO summary
m = df[df.event == "MACRO"]
metrics = ["ece", "nll", "brier", "cwece_damaged", "ece_damage_combined"]
t1 = m[m.metric.isin(metrics)].pivot(index="method", columns="metric", values="value").loc[order, metrics].round(3)
ci = m[m.metric == "ece"].set_index("method").loc[order]
t1["ece_CI"] = ci.ci_lo.round(3).astype(str) + "–" + ci.ci_hi.round(3).astype(str)
print(t1, "\n")

# Table 2: per-event ECE, identity vs temperature
e = df[(df.metric == "ece") & (df.event != "MACRO") & df.method.isin(["identity", "temperature"])]
t2 = e.pivot(index="event", columns="method", values="value").round(3)
t2["improved"] = t2.temperature < t2.identity
print(t2, "\nImproved on", t2.improved.sum(), "of", len(t2), "events")

t1.to_csv("table_macro_summary.csv", encoding="utf-8-sig")
t2.to_csv("table_per_event_ece.csv", encoding="utf-8-sig")