import gc, json, numpy as np, pandas as pd, joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

WORK = "/sessions/serene-gallant-hypatia/mnt/outputs/lt_work"
data = pd.read_pickle(f"{WORK}/combined.pkl")
bl = (data["Day"]=="Monday").values.copy()
y = data["is_attack"].values.copy()
del data; gc.collect()

split = json.load(open(f"{WORK}/split_indices.json"))
val_idx = np.array(split["validation_idx"]); test_idx = np.array(split["test_idx"])

order = np.load(f"{WORK}/host_order.npy")
same_host_prev = np.load(f"{WORK}/same_host_prev.npy")
all_sl = np.load(f"{WORK}/all_sl.npy")
m = joblib.load(f"{WORK}/hostlstm_model.joblib")

n = len(all_sl)
cur_idx = order[:-1][same_host_prev]
nxt_idx = order[1:][same_host_prev]
del order, same_host_prev; gc.collect()

score = np.zeros(n, dtype=np.float32)
BATCH = 200000
for s in range(0, len(cur_idx), BATCH):
    e = min(s+BATCH, len(cur_idx))
    pred = m.predict(all_sl[cur_idx[s:e]])
    err = np.mean((all_sl[nxt_idx[s:e]] - pred) ** 2, axis=1)
    score[nxt_idx[s:e]] = err

denom = max(np.percentile(score[bl], 99), 1e-6)
hostlstm_score = np.minimum(1.0, score/denom)
np.save(f"{WORK}/hostlstm_score.npy", hostlstm_score)
print("scoring done")

def find_thresh(scores, yv):
    best_f1, best_t = -1, 0.5
    for t in np.arange(0.15, 0.85, 0.01):
        f1 = f1_score(yv, (scores>=t).astype(int), zero_division=0)
        if f1>best_f1: best_f1, best_t = f1, t
    return best_t

t = find_thresh(hostlstm_score[val_idx], y[val_idx])
yp = (hostlstm_score[test_idx] >= t).astype(int)
yt = y[test_idx]
acc=accuracy_score(yt,yp); prec=precision_score(yt,yp,zero_division=0)
rec=recall_score(yt,yp,zero_division=0); f1=f1_score(yt,yp,zero_division=0)
auc=roc_auc_score(yt, hostlstm_score[test_idx])
cm=confusion_matrix(yt,yp); fpr=cm[0,1]/(cm[0,0]+cm[0,1])

result = {"accuracy":round(acc*100,1),"precision":round(prec*100,1),"recall":round(rec*100,1),
          "f1":round(f1*100,1),"auc_roc":round(auc,4),"fpr":round(fpr*100,1),"threshold":round(float(t),2)}
print("HOST-ORDERED LSTM-PROXY (fixed):", result)
json.dump(result, open(f"{WORK}/hostlstm_result.json","w"), indent=2)
