import torch
import pytest
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.dae_model import DenoisingAutoencoder

def test_denoising_autoencoder():
    dae = DenoisingAutoencoder(in_dim=41, hidden_dims=[32, 16], latent_dim=8)
    x = torch.randn(10, 41)
    recon = dae(x)
    assert recon.shape == x.shape
    assert not torch.isnan(recon).any()
