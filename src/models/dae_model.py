import copy
import torch
import torch.nn as nn
import numpy as np

class DenoisingAutoencoder(nn.Module):
    """
    Stage 2: Mirrored PyTorch Denoising Autoencoder (DAE).
    Default Architecture: 41 -> 32 -> 16 -> 8 -> 16 -> 32 -> 41
    Ablation Architecture: 41 -> 64 -> 32 -> 16 -> 32 -> 64 -> 41
    Uses p=0.15 masking + Gaussian noise during training. Loss is MSE to clean input.
    """
    def __init__(self, in_dim=41, hidden_dims=[32, 16], latent_dim=8, noise_factor=0.15):
        super().__init__()
        self.in_dim = in_dim
        self.noise_factor = noise_factor

        # Encoder
        enc_layers = []
        curr_dim = in_dim
        for h_dim in hidden_dims:
            enc_layers.append(nn.Linear(curr_dim, h_dim))
            enc_layers.append(nn.LeakyReLU(0.2))
            curr_dim = h_dim
        enc_layers.append(nn.Linear(curr_dim, latent_dim))
        enc_layers.append(nn.LeakyReLU(0.2))
        self.encoder = nn.Sequential(*enc_layers)

        # Decoder (Mirrored)
        dec_layers = []
        curr_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            dec_layers.append(nn.Linear(curr_dim, h_dim))
            dec_layers.append(nn.LeakyReLU(0.2))
            curr_dim = h_dim
        dec_layers.append(nn.Linear(curr_dim, in_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def add_noise(self, x):
        if self.training and self.noise_factor > 0:
            noise = torch.randn_like(x) * self.noise_factor
            mask = (torch.rand_like(x) > self.noise_factor).float()
            return x * mask + noise
        return x

    def forward(self, x):
        corrupted_x = self.add_noise(x)
        latent = self.encoder(corrupted_x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def fit_with_early_stopping(self, X_train, X_val, max_epochs=100, batch_size=256, lr=1e-3, patience=10, verbose=False):
        """
        Trains DAE on clean X_train using MSE loss to uncorrupted input.
        Monitors MSE loss on X_val with early stopping patience=10.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()

        train_tensor = torch.tensor(X_train, dtype=torch.float32)
        val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)

        loader = torch.utils.data.DataLoader(train_tensor, batch_size=batch_size, shuffle=True)

        best_val_loss = float("inf")
        best_model_weights = None
        patience_counter = 0

        for epoch in range(max_epochs):
            self.train()
            train_loss = 0.0
            for b_x in loader:
                b_x = b_x.to(device)
                optimizer.zero_grad()
                recon = self(b_x)
                loss = criterion(recon, b_x) # MSE to clean input
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(b_x)

            train_loss /= len(X_train)

            # Evaluate on Val A
            self.eval()
            with torch.no_grad():
                val_recon = self(val_tensor)
                val_loss = criterion(val_recon, val_tensor).item()

            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:03d}/{max_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

            if val_loss < best_val_loss - 1e-7:
                best_val_loss = val_loss
                best_model_weights = copy.deepcopy(self.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    if verbose:
                        print(f"  Early stopping triggered at epoch {epoch+1}. Best Val Loss: {best_val_loss:.6f}")
                    break

        if best_model_weights is not None:
            self.load_state_dict(best_model_weights)
        self.cpu()
        self.eval()
        return self

    def reconstruct(self, X):
        self.eval()
        with torch.no_grad():
            t_x = torch.tensor(X, dtype=torch.float32)
            recon = self(t_x).numpy()
        return recon
