import time, json, numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
import joblib, os

WORK = "/sessions/serene-gallant-hypatia/mnt/outputs/lt_work"
RANDOM_SEED = 42
t0=time.time()

order = np.load(f"{WORK}/host_order.npy")
same_host_prev = np.load(f"{WORK}/same_host_prev.npy")
all_sl = np.load(f"{WORK}/all_sl.npy")
data = pd.read_pickle(f"{WORK}/combined.pkl")
bl = (data["Day"]=="Monday").values

# pairs: (order[i], order[i+1]) valid if same_host_prev[i] True
cur_idx = order[:-1][same_host_prev]
nxt_idx = order[1:][same_host_prev]
print("total valid pairs:", len(cur_idx), time.time()-t0)

# restrict training pairs to Monday-only (both cur and nxt on Monday)
train_mask = bl[cur_idx] & bl[nxt_idx]
train_cur = cur_idx[train_mask]
train_nxt = nxt_idx[train_mask]
print("monday-only training pairs:", len(train_cur), time.time()-t0)

rng = np.random.RandomState(RANDOM_SEED)
CAP = 60000
if len(train_cur) > CAP:
    sel = rng.choice(len(train_cur), CAP, replace=False)
    train_cur = train_cur[sel]; train_nxt = train_nxt[sel]
print("capped training pairs:", len(train_cur))

X = all_sl[train_cur]; Y = all_sl[train_nxt]

MODEL_PATH = f"{WORK}/hostlstm_model.joblib"
STATE_PATH = f"{WORK}/hostlstm_state.json"
state = json.load(open(STATE_PATH)) if os.path.exists(STATE_PATH) else {"epochs_done":0}
TARGET_EPOCHS = 40; CHUNK = 8

if os.path.exists(MODEL_PATH):
    m = joblib.load(MODEL_PATH)
else:
    m = MLPRegressor(hidden_layer_sizes=(128,64), max_iter=1, warm_start=True, random_state=RANDOM_SEED)

did=0
while state["epochs_done"] < TARGET_EPOCHS and time.time()-t0 < 35 and did < CHUNK:
    m.fit(X, Y)
    state["epochs_done"] += 1; did += 1
joblib.dump(m, MODEL_PATH)
json.dump(state, open(STATE_PATH,"w"))
print(f"epochs_done={state['epochs_done']}/{TARGET_EPOCHS} elapsed={time.time()-t0:.1f}s")
