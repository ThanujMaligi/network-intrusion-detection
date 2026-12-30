import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder
from src.models.sre_calculator import SRECalculator

t0 = time.time()
d = "data/cache_unsw/seed_42"
X_tr = np.load(f"{d}/X_train_b.npy")[:500000]
X_va = np.load(f"{d}/X_val_a_b.npy")
X_te = np.load(f"{d}/X_test_b.npy")
att = np.load(f"{d}/attacks_dict.npy", allow_pickle=True).item()

scaler = NetFlowScaler().fit(X_tr)
X_tr_n = scaler.transform(X_tr)
X_va_n = scaler.transform(X_va)
X_te_n = scaler.transform(X_te)

np.random.seed(42)
torch.manual_seed(42)
dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
opt = torch.optim.Adam(dae.parameters(), lr=2e-3)
crit = nn.MSELoss()
t_tr = torch.tensor(X_tr_n, dtype=torch.float32)
t_va = torch.tensor(X_va_n, dtype=torch.float32)
best_val, best_w, pat = float("inf"), None, 0
bs = 2048
for ep in range(30):
    dae.train()
    perm = torch.randperm(len(t_tr))
    for i in range(0, len(t_tr), bs):
        bx = t_tr[perm[i : i + bs]]
        opt.zero_grad()
        loss = crit(dae(bx), bx)
        loss.backward()
        opt.step()
    dae.eval()
    with torch.no_grad():
        vl = crit(dae(t_va), t_va).item()
    if vl < best_val - 1e-6:
        best_val = vl
        best_w = copy.deepcopy(dae.state_dict())
        pat = 0
    else:
        pat += 1
        if pat >= 5:
            print(f"Early stop ep {ep+1}, val={best_val:.6f}")
            break
if best_w:
    dae.load_state_dict(best_w)
dae.eval()

rec_va = dae.reconstruct(X_va_n)
rec_te = dae.reconstruct(X_te_n)
sre = SRECalculator(eps=1e-8, percentile_cap=99.9).fit_benign_variances(X_va_n, rec_va)
s_te = sre.compute_sre(X_te_n, rec_te)

att_parts = []
for k, v in att.items():
    X_a = v["X"]
    if len(X_a) > 10000:
        np.random.seed(42)
        X_a = X_a[np.random.choice(len(X_a), 10000, replace=False)]
    att_parts.append(X_a)
X_att_n = scaler.transform(np.vstack(att_parts))
s_att = sre.compute_sre(X_att_n, dae.reconstruct(X_att_n))

y = np.concatenate([np.zeros(len(s_te)), np.ones(len(s_att))])
sc = np.concatenate([s_te, s_att])
auroc = roc_auc_score(y, sc)
p, r, _ = precision_recall_curve(y, sc)
prauc = auc(r, p)
th1 = np.quantile(s_te, 0.99)
tpr1 = np.mean(s_att >= th1)
th01 = np.quantile(s_te, 0.999)
tpr01 = np.mean(s_att >= th01)
print(f"Done in {time.time()-t0:.1f}s | AUROC={auroc:.4f} PR_AUC={prauc:.4f} TPR0.1%={tpr01:.4f} TPR1%={tpr1:.4f}", flush=True)
