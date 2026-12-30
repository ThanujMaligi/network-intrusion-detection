import os
import sys
import numpy as np
import torch

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.abspath(os.path.join(script_dir, ".."))
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

from src.preprocessing.data_loader import load_and_cache_dataset
from src.preprocessing.scaler import NetFlowScaler
from src.models.dae_model import DenoisingAutoencoder

models_dir = os.path.join(project_dir, "models")
os.makedirs(models_dir, exist_ok=True)

print("Pre-saving fast DAE weights for dashboard instant loading...")

for ds in ["unsw", "ids2018"]:
    cache_dir = os.path.join(project_dir, "data", f"cache_{ds}")
    for seed in [42, 43, 44, 45, 46]:
        model_path = os.path.join(models_dir, f"dae_{ds}_seed_{seed}.pt")
        scaler_path = os.path.join(models_dir, f"scaler_{ds}_seed_{seed}.npy")
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            print(f"Model already pre-saved for {ds.upper()} seed {seed}. Skipping.")
            continue
            
        seed_dir = os.path.join(cache_dir, f"seed_{seed}")
        X_tr = np.load(os.path.join(seed_dir, "X_train_b.npy"))
        X_va = np.load(os.path.join(seed_dir, "X_val_a_b.npy"))
        
        scaler = NetFlowScaler()
        scaler.fit(X_tr[:100000]) # Fast sample fit
        X_tr_n = scaler.transform(X_tr[:50000])
        X_va_n = scaler.transform(X_va)
        
        dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15)
        dae.fit_with_early_stopping(X_tr_n, X_va_n, max_epochs=3, batch_size=256, lr=1e-3, patience=2, verbose=False)
        
        torch.save(dae.model.state_dict(), model_path)
        np.save(scaler_path, scaler.mean)
        print(f"Pre-saved model weights for {ds.upper()} seed {seed} -> {model_path}")

print("Fast model weight pre-saving complete!")
