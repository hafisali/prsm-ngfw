import json, numpy as np, pandas as pd
from sklearn.metrics import f1_score

WORK = "/sessions/serene-gallant-hypatia/mnt/outputs/lt_work"
data = pd.read_pickle(f"{WORK}/combined.pkl")
split = json.load(open(f"{WORK}/split_indices.json"))
pub = json.load(open(f"{WORK}/prsm_results_v2_no_leakage.json"))
w = pub["optimal_weights"]

d1345 = np.load(f"{WORK}/channels_partial.npz")
d2 = np.load(f"{WORK}/d2.npy")
d6 = np.load(f"{WORK}/d6.npy")
dims = {"D1": d1345["D1"], "D2": d2, "D3": d1345["D3"], "D4": d1345["D4"], "D5": d1345["D5"], "D6": d6}

y = data["is_attack"].values
val_idx = np.array(split["validation_idx"]); test_idx = np.array(split["test_idx"])

prsm = sum(wv * np.nan_to_num(dims[k], nan=0.0) for k, wv in w.items())
eqw = sum((1/6) * np.nan_to_num(dims[k], nan=0.0) for k in dims)
ae = np.nan_to_num(dims["D2"], nan=0.0)

def find_thresh(scores, yv):
    best_f1, best_t = -1, 0.5
    for t in np.arange(0.15, 0.85, 0.01):
        f1 = f1_score(yv, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1: best_f1, best_t = f1, t
    return best_t

prsm_t = find_thresh(prsm[val_idx], y[val_idx])
eqw_t = find_thresh(eqw[val_idx], y[val_idx])
ae_t = find_thresh(ae[val_idx], y[val_idx])
print(f"thresholds (validation-selected): PRSM={prsm_t:.2f} EqW={eqw_t:.2f} AE={ae_t:.2f}")

ts = pd.to_datetime(data["Timestamp"], dayfirst=True, format="mixed", errors="coerce")
print("timestamp parse failures:", ts.isna().sum(), "/", len(ts))

test_mask = np.zeros(len(data), bool); test_mask[test_idx] = True
df = pd.DataFrame({"ts": ts, "label": data["Label"].values, "src": data["SourceIP"].values,
                    "prsm": prsm, "eqw": eqw, "ae": ae, "is_attack": y, "in_test": test_mask})
df = df.dropna(subset=["ts"])
atk = df[(df.is_attack==1) & df.in_test].copy()
print("attack rows in test with valid ts:", len(atk), "/", int(test_mask.sum() and df[df.in_test].is_attack.sum()))

INCIDENT_GAP_MIN = 30
incidents = []
for lbl, g in atk.groupby("label"):
    g = g.sort_values("ts")
    gap = g["ts"].diff() > pd.Timedelta(minutes=INCIDENT_GAP_MIN)
    for _, inc in g.groupby(gap.cumsum()):
        incidents.append((lbl, inc))
print("num incidents:", len(incidents))

results = []
for lbl, inc in incidents:
    row = {"category": lbl, "start": str(inc.ts.iloc[0]), "n_flows": int(len(inc))}
    for det, thr in (("prsm", prsm_t), ("eqw", eqw_t), ("ae", ae_t)):
        hit = inc[inc[det] >= thr]
        row[f"{det}_first"] = str(hit.ts.iloc[0]) if len(hit) else None
    for comp in ("eqw", "ae"):
        if row["prsm_first"] and row[f"{comp}_first"]:
            lead = (pd.Timestamp(row[f"{comp}_first"]) - pd.Timestamp(row["prsm_first"])).total_seconds()/60
            row[f"lead_vs_{comp}_min"] = round(lead, 1)
        elif row["prsm_first"] and not row[f"{comp}_first"]:
            row[f"lead_vs_{comp}_min"] = "comparator_never_alerted"
        else:
            row[f"lead_vs_{comp}_min"] = "prsm_missed_incident"
    results.append(row)

def summarize(comp):
    leads = [r[f"lead_vs_{comp}_min"] for r in results if isinstance(r[f"lead_vs_{comp}_min"], float)]
    never = sum(1 for r in results if r[f"lead_vs_{comp}_min"]=="comparator_never_alerted")
    missed = sum(1 for r in results if r[f"lead_vs_{comp}_min"]=="prsm_missed_incident")
    return {"n_incidents_total": len(results), "n_with_both_alerts": len(leads),
            "median_lead_min": round(float(np.median(leads)),1) if leads else None,
            "mean_lead_min": round(float(np.mean(leads)),1) if leads else None,
            "pct_prsm_first_or_equal": round(100*float(np.mean([l>=0 for l in leads])),1) if leads else None,
            "comparator_never_alerted": never, "prsm_missed": missed}

out = {"protocol": f"test partition only, incidents split at >{INCIDENT_GAP_MIN}min gaps per category; thresholds validation-selected; channels are a sandbox reconstruction (MLP proxy for D2, not the original Keras model)",
       "summary_vs_equal_weight": summarize("eqw"), "summary_vs_ae_only": summarize("ae"),
       "per_incident": results}
json.dump(out, open(f"{WORK}/lead_time_results.json","w"), indent=2)
print("vs equal-weight:", out["summary_vs_equal_weight"])
print("vs AE-only:    ", out["summary_vs_ae_only"])
