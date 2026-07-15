"""
PRSM Pipeline v2 -- CICIDS2017, no train/test leakage.

Issue fixed vs. v1 (prsm_cicids2017.py): weight grid-search and threshold
selection were previously performed on the SAME Tue-Fri rows used for the
reported Table III metrics. v2 splits Tue-Fri 50/50 into a VALIDATION set
(used for grid search + threshold selection) and a TEST set (used exactly
once, for final reported metrics). The split is stratified per attack
label so rare classes (e.g. Heartbleed, n=11) land on both sides. Split
indices are saved to disk for reproducibility.

Run modes:
  - On a machine WITH TensorFlow installed and the full CICIDS2017 CSVs:
    run with no extra flags (or --cap_large 0 --monday_train_cap 0) and
    D2 / the LSTM-only baseline use real Keras models (autoencoder +
    windowed LSTM) trained/evaluated on the full, uncapped data.
  - If TensorFlow is not importable, the script automatically falls back
    to sklearn MLPRegressor proxies for D2 and the LSTM baseline and
    stamps "tensorflow_used": false plus the proxy disclosure in the
    output JSON's run_metadata block -- never a silent substitution.
  - --cap_large / --monday_train_cap default to 0 (no cap = full data).
    Pass a positive integer only if you need to shrink runtime on
    constrained hardware; whatever value is actually used is written to
    run_metadata so every run is auditable.

Resumable: run this script repeatedly (each invocation picks up where
the last left off via checkpoint files in --work_dir) until it prints
"ALL STAGES COMPLETE". Delete --work_dir to force a completely fresh run
(e.g. after changing --cap_large).
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import mahalanobis
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
CAP_LARGE = 0          # per-category cap for high-volume classes in Tue-Fri pool (0 = no cap)
MONDAY_TRAIN_CAP = 0   # cap on Monday rows used to TRAIN D2/LSTM (0 = no cap)
GRID_SEARCH_SAMPLE = 0  # rows to subsample from validation for weight grid search (0 = use full validation)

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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_load(data_dir, work_dir):
    """Process one not-yet-loaded raw file per invocation; checkpoint to parquet."""
    state_path = os.path.join(work_dir, "load_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"done": []}

    remaining = [f for f in RAW_FILES if f not in state["done"]]
    if not remaining:
        return True  # stage complete

    f = remaining[0]
    day = f.split("-")[0]
    log(f"Loading {f} (day={day})...")
    df = pd.read_csv(os.path.join(data_dir, f), low_memory=False)
    df.columns = df.columns.str.strip()
    df["Day"] = day

    label_col = "Label" if "Label" in df.columns else [c for c in df.columns if c.strip() == "Label"][0]
    df["Label"] = df[label_col].astype(str).str.strip()
    df["is_attack"] = (df["Label"] != "BENIGN").astype(int)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ("is_attack",)]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    for c in numeric_cols:
        df[c] = df[c].astype(np.float32)

    keep_cols = numeric_cols + ["Day", "Label", "is_attack"]
    df = df[keep_cols]

    # Stratified cap per label within this file (keeps ALL rare rows, caps large ones).
    # CAP_LARGE == 0 means no cap: use every row.
    if CAP_LARGE and CAP_LARGE > 0:
        parts = []
        for lbl, g in df.groupby("Label"):
            if len(g) > CAP_LARGE:
                g = g.sample(n=CAP_LARGE, random_state=RANDOM_SEED)
            parts.append(g)
        df = pd.concat(parts, ignore_index=True)

    out_path = os.path.join(work_dir, f"raw_{day}_{len(state['done'])}.pkl")
    df.to_pickle(out_path)
    state["done"].append(f)
    json.dump(state, open(state_path, "w"))
    log(f"  saved {len(df)} rows (post-cap) -> {out_path}")
    return False  # more to do


def stage_combine(work_dir):
    combined_path = os.path.join(work_dir, "combined.pkl")
    if os.path.exists(combined_path):
        return True
    state = json.load(open(os.path.join(work_dir, "load_state.json")))
    if len(state["done"]) < len(RAW_FILES):
        return False
    log("Combining per-file parquet checkpoints...")
    parts = []
    for fn in sorted(os.listdir(work_dir)):
        if fn.startswith("raw_") and fn.endswith(".pkl"):
            parts.append(pd.read_pickle(os.path.join(work_dir, fn)))
    data = pd.concat(parts, ignore_index=True)
    feature_cols = [c for c in data.columns if c not in ("Day", "Label", "is_attack")]
    json.dump(feature_cols, open(os.path.join(work_dir, "feature_cols.json"), "w"))
    data.to_pickle(combined_path)
    log(f"  combined shape: {data.shape}")
    return True


def stage_split(work_dir):
    """Stratified 50/50 split of Tue-Fri into validation / test. Saves indices."""
    split_path = os.path.join(work_dir, "split_indices.json")
    if os.path.exists(split_path):
        return True
    log("Building baseline_mask / stratified validation-test split...")
    data = pd.read_pickle(os.path.join(work_dir, "combined.pkl"))
    data = data.reset_index(drop=True)

    baseline_mask = (data["Day"] == "Monday").values
    eval_idx = data.index[data["Day"] != "Monday"].to_numpy()
    eval_labels = data.loc[eval_idx, "Label"].to_numpy()

    val_idx_list, test_idx_list = [], []
    for lbl in np.unique(eval_labels):
        lbl_idx = eval_idx[eval_labels == lbl]
        if len(lbl_idx) == 1:
            # can't split a singleton both ways; put it in test (evaluation is the priority)
            test_idx_list.append(lbl_idx)
            continue
        v_idx, t_idx = train_test_split(lbl_idx, test_size=0.5, random_state=RANDOM_SEED)
        val_idx_list.append(v_idx)
        test_idx_list.append(t_idx)
    val_idx = np.concatenate(val_idx_list) if val_idx_list else np.array([], dtype=int)
    test_idx = np.concatenate(test_idx_list)

    split = {
        "baseline_idx": data.index[baseline_mask].tolist(),
        "validation_idx": sorted(val_idx.tolist()),
        "test_idx": sorted(test_idx.tolist()),
    }
    json.dump(split, open(split_path, "w"))
    log(f"  baseline(Mon)={baseline_mask.sum()}  validation={len(val_idx)}  test={len(test_idx)}")
    return True


def _select_features(feature_cols, keywords, limit):
    out = []
    for kw in keywords:
        for c in feature_cols:
            if kw.lower() in c.lower() and c not in out:
                out.append(c)
    return out[:limit] if out else feature_cols[:limit]


def stage_channels(work_dir):
    """Compute D1,D3,D4,D5,D6 (statistical, no leakage risk) on full loaded pool."""
    out_path = os.path.join(work_dir, "channels_stat.npz")
    if os.path.exists(out_path):
        return True
    log("Computing statistical channels D1,D3,D4,D5,D6...")
    data = pd.read_pickle(os.path.join(work_dir, "combined.pkl"))
    feature_cols = json.load(open(os.path.join(work_dir, "feature_cols.json")))
    bl = (data["Day"] == "Monday").values
    n = len(data)

    # D1: Mahalanobis traffic deviation
    tf_cols = _select_features(feature_cols, ["duration", "packet", "byte", "flow", "length", "iat"], 12)
    sc = MinMaxScaler()
    bl_s = sc.fit_transform(data.loc[bl, tf_cols].values)
    all_s = sc.transform(data[tf_cols].values)
    mu = bl_s.mean(axis=0)
    cov = np.cov(bl_s.T) + np.eye(len(tf_cols)) * 1e-6
    cov_inv = np.linalg.inv(cov)
    diff = all_s - mu
    d1 = np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff))
    d1 = np.minimum(1.0, d1 / max(np.percentile(d1[bl], 99), 1e-6))

    # D3: threat trigger rate (flag counts)
    threat_f = _select_features(feature_cols, ["syn", "fin", "rst", "psh", "urg", "ece", "cwe"], 99)
    score = data[threat_f].sum(axis=1).values
    mu3, sd3 = score[bl].mean(), max(score[bl].std(), 1e-6)
    d3 = np.clip((score - mu3) / (sd3 * 4), 0, 1)

    # D4: WildFire proxy (subflow/idle/active features)
    susp_f = _select_features(feature_cols, ["fwd", "init", "idle", "active", "subflow"], 8)
    sc4 = MinMaxScaler()
    sc4.fit(data.loc[bl, susp_f].values)  # fit on baseline only (no test leakage)
    all_s4 = sc4.transform(data[susp_f].values)
    mu4 = all_s4[bl].mean(axis=0)
    d4 = np.sqrt(np.sum((all_s4 - mu4) ** 2, axis=1))
    d4 = np.minimum(1.0, d4 / max(np.percentile(d4[bl], 99), 1e-6))

    # D5: policy-violation proxy
    viol_f = _select_features(feature_cols, ["rst", "fin", "down", "bulk", "avg"], 6)
    score5 = data[viol_f].sum(axis=1).values
    mu5, sd5 = score5[bl].mean(), max(score5[bl].std(), 1e-6)
    d5 = np.clip((score5 - mu5) / (sd5 * 3), 0, 1)

    # D6: temporal JS divergence (vectorized per-window, not per-row python loop)
    temp_f = _select_features(feature_cols, ["duration", "iat", "idle", "active"], 6)
    all_v = data[temp_f].values
    bl_v = all_v[bl]
    d6 = np.zeros(n, dtype=np.float64)
    n_bins = 24
    window = 200
    n_windows = int(np.ceil(n / window))
    for fi in range(len(temp_f)):
        col_bl = bl_v[:, fi]
        edges = np.histogram_bin_edges(col_bl[col_bl > 0], bins=n_bins)
        bl_h, _ = np.histogram(col_bl, bins=edges, density=True)
        bl_h = bl_h + 1e-10
        bl_h /= bl_h.sum()
        col_all = all_v[:, fi]
        for wi in range(n_windows):
            s, e = wi * window, min((wi + 1) * window, n)
            ch, _ = np.histogram(col_all[s:e], bins=edges, density=True)
            ch = ch + 1e-10
            ch /= ch.sum()
            m = 0.5 * (bl_h + ch)
            jsd = 0.5 * (np.sum(bl_h * np.log(bl_h / m)) + np.sum(ch * np.log(ch / m)))
            d6[s:e] += jsd / len(temp_f)
    d6 = np.nan_to_num(d6, nan=0.0)
    d6 = np.minimum(1.0, d6 / max(np.percentile(d6[bl], 99), 1e-6))

    np.savez(out_path, D1=d1, D3=d3, D4=d4, D5=d5, D6=d6)
    log("  D1,D3,D4,D5,D6 saved")
    return True


def stage_neural(work_dir):
    """Train D2 (App-ID proxy, autoencoder) and LSTM-only baseline on Monday only.
    Uses real Keras models if TensorFlow is importable; otherwise falls back to
    sklearn MLPRegressor proxies and discloses that in run_metadata (written in
    stage_finalize) plus a NEURAL_BACKEND marker saved alongside the arrays."""
    out_path = os.path.join(work_dir, "channels_neural.npz")
    if os.path.exists(out_path):
        return True
    data = pd.read_pickle(os.path.join(work_dir, "combined.pkl"))
    feature_cols = json.load(open(os.path.join(work_dir, "feature_cols.json")))
    bl = (data["Day"] == "Monday").values
    bl_idx_all = np.where(bl)[0]
    if MONDAY_TRAIN_CAP and MONDAY_TRAIN_CAP > 0 and len(bl_idx_all) > MONDAY_TRAIN_CAP:
        train_idx = np.random.RandomState(RANDOM_SEED).choice(bl_idx_all, MONDAY_TRAIN_CAP, replace=False)
    else:
        train_idx = bl_idx_all

    app_f = _select_features(feature_cols, ["port", "protocol", "psh", "urg", "syn", "fin", "rst",
                                             "ack", "packet", "segment", "window", "header"], 36)
    variances = data[feature_cols].var()
    top_f = variances.nlargest(20).index.tolist()

    if TF_AVAILABLE:
        log(f"Training REAL Keras autoencoder (D2) + windowed LSTM baseline on {len(train_idx)} Monday rows...")
        tf.random.set_seed(RANDOM_SEED)

        # --- D2: real Keras autoencoder ---
        sc2 = MinMaxScaler()
        sc2.fit(data.loc[bl, app_f].values)  # fit on baseline only (no test leakage)
        all_s2 = sc2.transform(data[app_f].values).astype(np.float32)
        inp = layers.Input(shape=(len(app_f),))
        x = layers.Dense(24, activation="relu")(inp)
        x = layers.Dense(10, activation="relu")(x)
        x = layers.Dense(24, activation="relu")(x)
        out = layers.Dense(len(app_f), activation="linear")(x)
        ae = models.Model(inp, out)
        ae.compile(optimizer="adam", loss="mse")
        es = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        ae.fit(all_s2[train_idx], all_s2[train_idx], epochs=30, batch_size=256,
               validation_split=0.1, verbose=0, callbacks=[es])
        recon = ae.predict(all_s2, batch_size=1024, verbose=0)
        err2 = np.mean((all_s2 - recon) ** 2, axis=1)
        d2 = np.minimum(1.0, err2 / max(np.percentile(err2[bl], 99), 1e-6))

        # --- LSTM-only baseline: real windowed Keras LSTM predicting next row ---
        timesteps = 10
        sc_l = MinMaxScaler()
        sc_l.fit(data.loc[bl, top_f].values)  # fit on baseline only (no test leakage)
        all_sl = sc_l.transform(data[top_f].values).astype(np.float32)
        bl_ordered = np.sort(train_idx)
        seq = all_sl[bl_ordered]
        n_seq = len(seq) - timesteps
        if n_seq > 1000:
            # vectorized windowing (no per-row Python loop -- matters at ~2.8M rows)
            X_train = np.lib.stride_tricks.sliding_window_view(
                seq, timesteps, axis=0)[:n_seq].transpose(0, 2, 1).copy()
            y_train = seq[timesteps:timesteps + n_seq]
            inp_l = layers.Input(shape=(timesteps, len(top_f)))
            xl = layers.LSTM(64)(inp_l)
            xl = layers.Dense(32, activation="relu")(xl)
            out_l = layers.Dense(len(top_f), activation="linear")(xl)
            lstm_model = models.Model(inp_l, out_l)
            lstm_model.compile(optimizer="adam", loss="mse")
            es2 = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
            lstm_model.fit(X_train, y_train, epochs=30, batch_size=256,
                            validation_split=0.1, verbose=0, callbacks=[es2])

            lstm_err = np.zeros(len(data), dtype=np.float64)
            n_all = len(all_sl) - timesteps
            X_all = np.lib.stride_tricks.sliding_window_view(
                all_sl, timesteps, axis=0)[:n_all].transpose(0, 2, 1).copy()
            pred_all = lstm_model.predict(X_all, batch_size=1024, verbose=0)
            actual = all_sl[timesteps:timesteps + n_all]
            lstm_err[timesteps:timesteps + n_all] = np.mean((actual - pred_all) ** 2, axis=1)
            lstm_score = np.minimum(1.0, lstm_err / max(np.percentile(lstm_err[bl], 99), 1e-6))
            backend = "keras_lstm_and_autoencoder"
        else:
            log("  WARNING: too few Monday rows for windowed LSTM, falling back to sklearn MLP for LSTM baseline only")
            lstm_score, backend = _sklearn_lstm_proxy(all_sl, bl, train_idx), "keras_autoencoder_sklearn_lstm_fallback"
    else:
        log("TensorFlow not importable -- training sklearn MLPRegressor proxies for D2 and LSTM baseline...")
        sc2 = MinMaxScaler()
        sc2.fit(data.loc[bl, app_f].values)  # fit on baseline only (no test leakage)
        all_s2 = sc2.transform(data[app_f].values)
        ae = MLPRegressor(hidden_layer_sizes=(24, 10, 24), max_iter=200, random_state=RANDOM_SEED,
                           early_stopping=True)
        ae.fit(all_s2[train_idx], all_s2[train_idx])
        recon = ae.predict(all_s2)
        err2 = np.mean((all_s2 - recon) ** 2, axis=1)
        d2 = np.minimum(1.0, err2 / max(np.percentile(err2[bl], 99), 1e-6))

        sc_l = MinMaxScaler()
        sc_l.fit(data.loc[bl, top_f].values)  # fit on baseline only (no test leakage)
        all_sl = sc_l.transform(data[top_f].values)
        lstm_score = _sklearn_lstm_proxy(all_sl, bl, train_idx)
        backend = "sklearn_mlp_proxies_no_tensorflow"

    np.savez(out_path, D2=d2, LSTM=lstm_score)
    with open(os.path.join(work_dir, "neural_backend.json"), "w") as fh:
        json.dump({"backend": backend, "tensorflow_used": TF_AVAILABLE,
                   "monday_train_rows": int(len(train_idx))}, fh)
    log(f"  D2, LSTM-proxy saved (backend={backend}, trained on {len(train_idx)} Monday rows)")
    return True


def _sklearn_lstm_proxy(all_sl, bl, train_idx):
    """Fallback: MLP predicting next row from current row (Monday-ordered)."""
    bl_ordered = np.sort(train_idx)
    X_train = all_sl[bl_ordered[:-1]]
    y_train = all_sl[bl_ordered[1:]]
    lstm_proxy = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200, random_state=RANDOM_SEED,
                               early_stopping=True)
    lstm_proxy.fit(X_train, y_train)
    pred = lstm_proxy.predict(all_sl)
    lstm_err = np.zeros(len(all_sl))
    lstm_err[1:] = np.mean((all_sl[1:] - pred[:-1]) ** 2, axis=1)
    return np.minimum(1.0, lstm_err / max(np.percentile(lstm_err[bl], 99), 1e-6))


def _evaluate(scores, y, thresh):
    scores = np.nan_to_num(scores, nan=0.0)
    yp = (scores >= thresh).astype(int)
    acc = accuracy_score(y, yp)
    prec = precision_score(y, yp, zero_division=0)
    rec = recall_score(y, yp, zero_division=0)
    f1 = f1_score(y, yp, zero_division=0)
    try:
        auc = roc_auc_score(y, scores)
    except Exception:
        auc = 0.0
    cm = confusion_matrix(y, yp)
    fpr = cm[0, 1] / (cm[0, 0] + cm[0, 1]) if cm.shape[0] > 1 and (cm[0, 0] + cm[0, 1]) > 0 else 0.0
    return {"accuracy": round(acc * 100, 1), "precision": round(prec * 100, 1),
            "recall": round(rec * 100, 1), "f1": round(f1 * 100, 1),
            "auc_roc": round(auc, 4), "fpr": round(fpr * 100, 1)}


def _find_thresh(scores, y):
    best_f1, best_t = -1, 0.5
    for t in np.arange(0.15, 0.85, 0.01):
        f1 = f1_score(y, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def stage_finalize(work_dir):
    out_path = os.path.join(work_dir, "prsm_results_v2_no_leakage.json")
    if os.path.exists(out_path):
        return True
    log("Grid-search on VALIDATION only, final metrics on TEST only...")
    data = pd.read_pickle(os.path.join(work_dir, "combined.pkl")).reset_index(drop=True)
    split = json.load(open(os.path.join(work_dir, "split_indices.json")))
    stat = np.load(os.path.join(work_dir, "channels_stat.npz"))
    neu = np.load(os.path.join(work_dir, "channels_neural.npz"))

    dims = {"D1": stat["D1"], "D2": neu["D2"], "D3": stat["D3"], "D4": stat["D4"],
            "D5": stat["D5"], "D6": stat["D6"]}
    lstm_scores = neu["LSTM"]
    y = data["is_attack"].values

    val_idx = np.array(split["validation_idx"])
    test_idx = np.array(split["test_idx"])

    # --- Grid search weights on VALIDATION only ---
    # GRID_SEARCH_SAMPLE == 0 means: use the FULL validation set for tuning (default,
    # intended for a real machine). Set > 0 only to shrink runtime on constrained
    # hardware -- either way the exact rows used are recorded in run_metadata.
    if GRID_SEARCH_SAMPLE and GRID_SEARCH_SAMPLE > 0 and len(val_idx) > GRID_SEARCH_SAMPLE:
        val_labels = data.loc[val_idx, "Label"].values
        gs_parts = []
        rng = np.random.RandomState(RANDOM_SEED)
        for lbl in np.unique(val_labels):
            lbl_idx = val_idx[val_labels == lbl]
            frac = GRID_SEARCH_SAMPLE / len(val_idx)
            n_take = max(1, int(round(len(lbl_idx) * frac)))
            n_take = min(n_take, len(lbl_idx))
            gs_parts.append(rng.choice(lbl_idx, n_take, replace=False))
        gs_idx = np.concatenate(gs_parts)
    else:
        gs_idx = val_idx
    log(f"  grid-search tuning set: {len(gs_idx)} of {len(val_idx)} validation rows")

    keys = list(dims.keys())
    y_gs = y[gs_idx]
    dims_gs = {k: np.nan_to_num(v[gs_idx], nan=0.0) for k, v in dims.items()}
    steps = np.arange(0.05, 0.45, 0.05)
    best_auc, best_w = -1, None
    count = 0
    for w1 in steps:
        for w2 in steps:
            for w3 in steps:
                for w4 in steps:
                    rem = 1.0 - w1 - w2 - w3 - w4
                    if rem < 0.05:
                        continue
                    for w5 in np.arange(0.05, rem, 0.05):
                        w6 = rem - w5
                        if w6 < 0.01:
                            continue
                        p = (w1 * dims_gs["D1"] + w2 * dims_gs["D2"] + w3 * dims_gs["D3"]
                             + w4 * dims_gs["D4"] + w5 * dims_gs["D5"] + w6 * dims_gs["D6"])
                        try:
                            a = roc_auc_score(y_gs, p)
                        except Exception:
                            continue
                        if a > best_auc:
                            best_auc = a
                            best_w = dict(zip(keys, [float(w1), float(w2), float(w3), float(w4), float(w5), float(w6)]))
                        count += 1
    log(f"  grid search: {count} combos on {len(gs_idx)}-row subsample, best AUC={best_auc:.4f}")

    prsm_val = sum(w * np.nan_to_num(dims[k][val_idx], nan=0.0) for k, w in best_w.items())
    thresh = _find_thresh(prsm_val, y[val_idx])
    log(f"  threshold selected on validation: {thresh:.2f}")

    # --- Final metrics on TEST ONLY (never touched above) ---
    prsm_test = sum(w * np.nan_to_num(dims[k][test_idx], nan=0.0) for k, w in best_w.items())
    prsm_result = _evaluate(prsm_test, y[test_idx], thresh)

    # Baselines, also tuned on validation, scored on test
    lt = _find_thresh(lstm_scores[val_idx], y[val_idx])
    lstm_result = _evaluate(lstm_scores[test_idx], y[test_idx], lt)

    at = _find_thresh(dims["D2"][val_idx], y[val_idx])
    ae_result = _evaluate(dims["D2"][test_idx], y[test_idx], at)

    eq_w = {k: 1 / 6 for k in keys}
    uw_val = sum(eq_w[k] * np.nan_to_num(dims[k][val_idx], nan=0.0) for k in keys)
    ut = _find_thresh(uw_val, y[val_idx])
    uw_test = sum(eq_w[k] * np.nan_to_num(dims[k][test_idx], nan=0.0) for k in keys)
    uw_result = _evaluate(uw_test, y[test_idx], ut)

    best_single_name, best_single_val_auc = "", -1
    for k in keys:
        try:
            a = roc_auc_score(y[val_idx], dims[k][val_idx])
        except Exception:
            a = -1
        if a > best_single_val_auc:
            best_single_val_auc, best_single_name = a, k
    bt = _find_thresh(dims[best_single_name][val_idx], y[val_idx])
    best_single_result = _evaluate(dims[best_single_name][test_idx], y[test_idx], bt)

    # Per-category hit rates on TEST split
    labels_test = data.loc[test_idx, "Label"].values
    per_attack = {}
    for lbl in np.unique(labels_test[labels_test != "BENIGN"]):
        mask = labels_test == lbl
        n_count = int(mask.sum())
        idx_sub = test_idx[mask]
        yp = (prsm_test[mask] >= thresh).astype(int)
        det_rate = float(yp.mean() * 100) if n_count else 0.0
        per_attack[lbl] = {"det_rate": round(det_rate, 1), "count": n_count,
                            "prsm_mean": round(float(prsm_test[mask].mean()), 3) if n_count else None}

    # Ablation on TEST, weights fixed from validation grid search
    full_auc = prsm_result["auc_roc"]
    ablation = {}
    for rm in keys:
        rw = {k: v for k, v in best_w.items() if k != rm}
        tot = sum(rw.values())
        rw = {k: v / tot for k, v in rw.items()}
        rp = sum(w * np.nan_to_num(dims[k][test_idx], nan=0.0) for k, w in rw.items())
        try:
            ra = roc_auc_score(y[test_idx], rp)
        except Exception:
            ra = 0.0
        ablation[rm] = {"auc_without": round(ra, 4), "drop": round(full_auc - ra, 4)}

    neural_backend_path = os.path.join(work_dir, "neural_backend.json")
    neural_backend = json.load(open(neural_backend_path)) if os.path.exists(neural_backend_path) else \
        {"backend": "unknown", "tensorflow_used": False, "monday_train_rows": None}

    run_metadata = {
        "tensorflow_used": neural_backend["tensorflow_used"],
        "neural_backend": neural_backend["backend"],
        "monday_rows_used_to_train_neural_channels": neural_backend["monday_train_rows"],
        "per_category_cap_applied_at_load_time": CAP_LARGE if (CAP_LARGE and CAP_LARGE > 0) else "no_cap_full_data",
        "monday_train_cap_setting": MONDAY_TRAIN_CAP if (MONDAY_TRAIN_CAP and MONDAY_TRAIN_CAP > 0) else "no_cap_full_data",
        "grid_search_rows_used": int(len(gs_idx)),
        "validation_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "baseline_size": int((data["Day"] == "Monday").sum()),
        "total_rows_loaded": int(len(data)),
        "grid_search_performed_on": "validation_only",
        "threshold_selected_on": "validation_only",
        "reported_metrics_computed_on": "test_only_untouched_by_tuning",
        "random_seed": RANDOM_SEED,
    }

    results = {
        "prsm": prsm_result, "lstm_only": lstm_result, "ae_only": ae_result,
        "unweighted": uw_result, "best_single": best_single_result,
        "best_single_name": best_single_name,
        "per_attack": per_attack, "ablation": ablation,
        "optimal_weights": best_w, "threshold": thresh,
        "run_metadata": run_metadata,
    }
    json.dump(results, open(out_path, "w"), indent=2, default=str)
    log(f"SAVED {out_path}")
    log(f"PRSM test-set result: {prsm_result}")
    return True


def main():
    global CAP_LARGE, MONDAY_TRAIN_CAP, GRID_SEARCH_SAMPLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--work_dir", default="prsm_v2_work")
    ap.add_argument("--cap_large", type=int, default=0,
                     help="Per-category row cap for Tue-Fri pool. 0 (default) = no cap, use all rows.")
    ap.add_argument("--monday_train_cap", type=int, default=0,
                     help="Cap on Monday rows used to train D2/LSTM. 0 (default) = no cap, use all rows.")
    ap.add_argument("--grid_search_sample", type=int, default=0,
                     help="Rows to subsample from validation for the weight grid search. "
                          "0 (default) = use the full validation set.")
    args = ap.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    CAP_LARGE = args.cap_large
    MONDAY_TRAIN_CAP = args.monday_train_cap
    GRID_SEARCH_SAMPLE = args.grid_search_sample

    log(f"TensorFlow available: {TF_AVAILABLE}")
    log(f"cap_large={CAP_LARGE or 'no cap'}  monday_train_cap={MONDAY_TRAIN_CAP or 'no cap'}  "
        f"grid_search_sample={GRID_SEARCH_SAMPLE or 'full validation'}")

    stages = [
        ("load", lambda: stage_load(args.data_dir, args.work_dir)),
        ("combine", lambda: stage_combine(args.work_dir)),
        ("split", lambda: stage_split(args.work_dir)),
        ("channels_stat", lambda: stage_channels(args.work_dir)),
        ("channels_neural", lambda: stage_neural(args.work_dir)),
        ("finalize", lambda: stage_finalize(args.work_dir)),
    ]

    for name, fn in stages:
        t0 = time.time()
        done = fn()
        log(f"stage '{name}' -> {'complete' if done else 'partial, resume needed'} ({time.time()-t0:.1f}s)")
        if not done:
            log("STAGE INCOMPLETE -- re-run this script to continue.")
            return
    log("ALL STAGES COMPLETE")


if __name__ == "__main__":
    main()
