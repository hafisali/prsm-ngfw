#!/usr/bin/env python3
"""
lead_time_analysis.py -- Empirical lead-time measurement for PRSM.
===================================================================
Measures, per attack incident, how many minutes PRSM's first
elevated score precedes the first alert from two reference
detectors (equal-weight composite, AE-only), each operating at its
own validation-selected threshold. Positive median lead time =
evidence for the "Proactive" claim; zero/negative = the claim is
not supported and the paper keeps the renamed framing instead.

REQUIREMENTS
  - The completed prsm_v2_work directory from your full clean run
    (combined.pkl, split_indices.json, channels_stat.npz,
     channels_neural.npz) -- NOTHING is retrained.
  - The original CICIDS2017 MachineLearningCSV files (for the
    Timestamp column, which the pipeline dropped as non-numeric).

USAGE
  python lead_time_analysis.py --data_dir <CSV dir> --work_dir prsm_v2_work

HONESTY RULES BAKED IN
  - Timestamps are re-attached in the EXACT concatenation order the
    pipeline used (lexicographic raw_*.pkl order), and row counts are
    asserted per file -- the script aborts rather than misalign.
  - CICIDS2017's known 12-hour-clock ambiguity (afternoon files
    lacking AM/PM) is corrected by within-file monotonic repair, and
    the number of repaired rows is reported in the output.
  - Incidents where PRSM never crosses its threshold are NOT dropped:
    they are reported as 'missed' and excluded only from the lead-time
    median with the exclusion count printed alongside.
  - All numbers go to lead_time_results.json; the paper is updated
    from that file only.
"""

import argparse, json, os, sys
import numpy as np
import pandas as pd

RAW_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]
INCIDENT_GAP_MIN = 30      # a >30-minute quiet gap splits a category into separate incidents
SEED = 42


def pipeline_file_order():
    """Replicate stage_combine's lexicographic ordering of raw_{day}_{i}.pkl."""
    names = []
    for i, f in enumerate(RAW_FILES):
        day = f.split("-")[0]
        names.append((f"raw_{day}_{i}.pkl", f))
    names.sort(key=lambda t: t[0])          # lexicographic, as sorted(os.listdir())
    return [f for _, f in names]


def load_timestamps(data_dir, expected_counts):
    """Read Timestamp column from each CSV in pipeline order; assert alignment."""
    ts_parts, repaired_total = [], 0
    for f, exp_n in zip(pipeline_file_order(), expected_counts):
        path = os.path.join(data_dir, f)
        df = pd.read_csv(path, usecols=lambda c: c.strip() == "Timestamp", low_memory=False)
        col = df.columns[0]
        ts = pd.to_datetime(df[col].str.strip(), dayfirst=True, format="mixed", errors="coerce")
        if len(ts) != exp_n:
            sys.exit(f"ABORT: {f} has {len(ts)} rows but pipeline stored {exp_n} -- "
                     f"row alignment cannot be guaranteed; was a cap used in the run?")
        # Monotonic repair for the known missing-AM/PM ambiguity: if time jumps
        # backwards by >6h within a file, add 12h to the trailing segment.
        tv = ts.to_numpy()
        repaired = 0
        for k in range(1, len(tv)):
            if pd.notna(tv[k]) and pd.notna(tv[k - 1]) and tv[k] < tv[k - 1] - np.timedelta64(6, "h"):
                tv[k:] = tv[k:] + np.timedelta64(12, "h")
                repaired += 1
        repaired_total += repaired
        ts_parts.append(pd.Series(tv))
    return pd.concat(ts_parts, ignore_index=True), repaired_total


def find_thresh(scores, y):
    best_f1, best_t = -1.0, 0.5
    for t in np.arange(0.15, 0.85, 0.01):
        yp = (scores >= t).astype(int)
        tp = int(((yp == 1) & (y == 1)).sum()); fp = int(((yp == 1) & (y == 0)).sum())
        fn = int(((yp == 0) & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--work_dir", default="prsm_v2_work")
    args = ap.parse_args()

    data = pd.read_pickle(os.path.join(args.work_dir, "combined.pkl")).reset_index(drop=True)
    split = json.load(open(os.path.join(args.work_dir, "split_indices.json")))
    stat = np.load(os.path.join(args.work_dir, "channels_stat.npz"))
    neu = np.load(os.path.join(args.work_dir, "channels_neural.npz"))
    dims = {"D1": stat["D1"], "D2": neu["D2"], "D3": stat["D3"],
            "D4": stat["D4"], "D5": stat["D5"], "D6": stat["D6"]}
    y = data["is_attack"].values
    val_idx = np.array(split["validation_idx"]); test_idx = np.array(split["test_idx"])

    # Row counts per file, in pipeline order, from the Day column run-lengths
    day_series = data["Day"].values
    boundaries = [0] + [i for i in range(1, len(day_series)) if day_series[i] != day_series[i - 1]] + [len(day_series)]
    expected_counts = [boundaries[i + 1] - boundaries[i] for i in range(len(boundaries) - 1)]
    if len(expected_counts) != len(RAW_FILES):
        sys.exit(f"ABORT: expected {len(RAW_FILES)} file segments, found {len(expected_counts)}")

    print("Attaching timestamps in pipeline order...")
    ts, repaired = load_timestamps(args.data_dir, expected_counts)
    print(f"  timestamps attached to all {len(ts):,} rows ({repaired} monotonic AM/PM repairs)")

    # Scores under the frozen validated configuration (weights from the clean run)
    w = json.load(open(os.path.join(args.work_dir, "prsm_results_v2_no_leakage.json")))["optimal_weights"]
    prsm = sum(wv * np.nan_to_num(dims[k], nan=0.0) for k, wv in w.items())
    eqw = sum((1 / 6) * np.nan_to_num(dims[k], nan=0.0) for k in dims)
    ae = np.nan_to_num(dims["D2"], nan=0.0)

    prsm_t = json.load(open(os.path.join(args.work_dir, "prsm_results_v2_no_leakage.json")))["threshold"]
    eqw_t = find_thresh(eqw[val_idx], y[val_idx])
    ae_t = find_thresh(ae[val_idx], y[val_idx])
    print(f"  thresholds (validation-selected): PRSM={prsm_t:.2f} EqW={eqw_t:.2f} AE={ae_t:.2f}")

    # Build incidents on the TEST partition only
    test_mask = np.zeros(len(data), bool); test_mask[test_idx] = True
    df = pd.DataFrame({"ts": ts, "label": data["Label"].values,
                       "prsm": prsm, "eqw": eqw, "ae": ae,
                       "is_attack": y, "in_test": test_mask}).dropna(subset=["ts"])
    atk = df[(df.is_attack == 1) & df.in_test].sort_values("ts")

    incidents, results = [], []
    for lbl, g in atk.groupby("label"):
        g = g.sort_values("ts")
        gap = g["ts"].diff() > pd.Timedelta(minutes=INCIDENT_GAP_MIN)
        for _, inc in g.groupby(gap.cumsum()):
            incidents.append((lbl, inc))

    for lbl, inc in incidents:
        row = {"category": lbl, "start": str(inc.ts.iloc[0]), "n_flows": int(len(inc))}
        for det, thr in (("prsm", prsm_t), ("eqw", eqw_t), ("ae", ae_t)):
            hit = inc[inc[det] >= thr]
            row[f"{det}_first"] = str(hit.ts.iloc[0]) if len(hit) else None
        for comp in ("eqw", "ae"):
            if row["prsm_first"] and row[f"{comp}_first"]:
                lead = (pd.Timestamp(row[f"{comp}_first"]) - pd.Timestamp(row["prsm_first"])).total_seconds() / 60
                row[f"lead_vs_{comp}_min"] = round(lead, 1)
            elif row["prsm_first"] and not row[f"{comp}_first"]:
                row[f"lead_vs_{comp}_min"] = "comparator_never_alerted"
            else:
                row[f"lead_vs_{comp}_min"] = "prsm_missed_incident"
        results.append(row)

    def summarize(comp):
        leads = [r[f"lead_vs_{comp}_min"] for r in results if isinstance(r[f"lead_vs_{comp}_min"], float)]
        never = sum(1 for r in results if r[f"lead_vs_{comp}_min"] == "comparator_never_alerted")
        missed = sum(1 for r in results if r[f"lead_vs_{comp}_min"] == "prsm_missed_incident")
        return {"n_incidents_total": len(results), "n_with_both_alerts": len(leads),
                "median_lead_min": round(float(np.median(leads)), 1) if leads else None,
                "mean_lead_min": round(float(np.mean(leads)), 1) if leads else None,
                "pct_prsm_first_or_equal": round(100 * float(np.mean([l >= 0 for l in leads])), 1) if leads else None,
                "comparator_never_alerted": never, "prsm_missed": missed}

    out = {"protocol": f"test partition only; incidents = per-category bursts split at >{INCIDENT_GAP_MIN} min gaps; "
                       "all thresholds validation-selected; comparators are the paper's own baselines, not a signature IDS",
           "timestamp_monotonic_repairs": int(repaired),
           "summary_vs_equal_weight": summarize("eqw"),
           "summary_vs_ae_only": summarize("ae"),
           "per_incident": results}
    path = os.path.join(args.work_dir, "lead_time_results.json")
    json.dump(out, open(path, "w"), indent=2)
    print(f"\nSAVED {path}")
    print("vs equal-weight:", out["summary_vs_equal_weight"])
    print("vs AE-only:    ", out["summary_vs_ae_only"])
    print("\nIf median lead <= 0 or PRSM misses most incidents, 'Proactive' stays unsupported -- no spin.")


if __name__ == "__main__":
    main()
