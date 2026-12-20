
import torch
import torch.nn as nn


class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Encoder: compress input data
        self.encoder = nn.Sequential(
            nn.Linear(6, 4),
            nn.ReLU(),
            nn.Linear(4, 2)
        )

        # Decoder: reconstruct input data
        self.decoder = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 6)
        )

    def forward(self, x):

        encoded = self.encoder(x)

        reconstructed = self.decoder(encoded)

        return reconstructed
