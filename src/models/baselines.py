import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

class PlainAutoencoder(nn.Module):
    """
    Plain Autoencoder (Baseline): Same architecture as DAE (41 -> 32 -> 16 -> 8),
    no masking/Gaussian noise, trained with MSE loss to clean input.
    """
    def __init__(self, in_dim=41, hidden_dims=[32, 16], latent_dim=8):
        super().__init__()
        enc_layers = []
        curr_dim = in_dim
        for h_dim in hidden_dims:
            enc_layers.append(nn.Linear(curr_dim, h_dim))
            enc_layers.append(nn.LeakyReLU(0.2))
            curr_dim = h_dim
        enc_layers.append(nn.Linear(curr_dim, latent_dim))
        enc_layers.append(nn.LeakyReLU(0.2))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        curr_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            dec_layers.append(nn.Linear(curr_dim, h_dim))
            dec_layers.append(nn.LeakyReLU(0.2))
            curr_dim = h_dim
        dec_layers.append(nn.Linear(curr_dim, in_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def fit_model(self, X_train, max_epochs=15, batch_size=256, lr=1e-3):
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        loader = torch.utils.data.DataLoader(torch.tensor(X_train, dtype=torch.float32), batch_size=batch_size, shuffle=True)
        self.train()
        for _ in range(max_epochs):
            for b_x in loader:
                optimizer.zero_grad()
                l = criterion(self(b_x), b_x)
                l.backward()
                optimizer.step()
        self.eval()
        return self

    def compute_mse_scores(self, X):
        self.eval()
        with torch.no_grad():
            t_x = torch.tensor(X, dtype=torch.float32)
            recon = self(t_x).numpy()
        return np.mean((X - recon) ** 2, axis=1)

class IsolationForestBaseline:
    """
    Isolation Forest Baseline (Config A: n_estimators=100, max_samples='auto').
    Returns anomaly scores (-score_samples so higher means more anomalous).
    """
    def __init__(self, n_estimators=100, max_samples='auto', random_state=42):
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples, random_state=random_state, n_jobs=-1)

    def fit(self, X_train):
        self.model.fit(X_train)
        return self

    def compute_anomaly_scores(self, X):
        return -self.model.score_samples(X)

class PCAReconstructionBaseline:
    """
    One-Class PCA Reconstruction Baseline.
    Projects data into top-k components and measures reconstruction error.
    """
    def __init__(self, n_components=16):
        self.pca = PCA(n_components=n_components)

    def fit(self, X_train):
        self.pca.fit(X_train)
        return self

    def compute_anomaly_scores(self, X):
        proj = self.pca.transform(X)
        recon = self.pca.inverse_transform(proj)
        return np.mean((X - recon) ** 2, axis=1)
