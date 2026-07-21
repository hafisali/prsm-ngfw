import time, json, numpy as np, pandas as pd
from sklearn.preprocessing import MinMaxScaler

WORK = "/sessions/serene-gallant-hypatia/mnt/outputs/lt_work"
t0=time.time()
data = pd.read_pickle(f"{WORK}/combined.pkl")
ts = pd.to_datetime(data["Timestamp"], dayfirst=True, format="mixed", errors="coerce")
data["ts_parsed"] = ts
bl = (data["Day"] == "Monday").values
feature_cols = [c for c in data.columns if c not in ("Day","Label","is_attack","Timestamp","SourceIP","ts_parsed")]

variances = data[feature_cols].var()
top_f = variances.nlargest(20).index.tolist()
print("top_f selected", time.time()-t0)

# Sort by (SourceIP, ts) to get per-host chronological order; keep original index to map back
order = data.sort_values(["SourceIP","ts_parsed"], kind="mergesort").index.to_numpy()
same_host_prev = (data["SourceIP"].values[order][:-1] == data["SourceIP"].values[order][1:])
print("sorted, valid consecutive same-host pairs:", same_host_prev.sum(), "/", len(order)-1, "time", time.time()-t0)

np.save(f"{WORK}/host_order.npy", order)
np.save(f"{WORK}/same_host_prev.npy", same_host_prev)

sc_l = MinMaxScaler()
sc_l.fit(data.loc[bl, top_f].values)
all_sl = sc_l.transform(data[top_f].values).astype(np.float32)
np.save(f"{WORK}/all_sl.npy", all_sl)
with open(f"{WORK}/top_f.json","w") as fh: json.dump(top_f, fh)
print("scaled features saved", time.time()-t0)
