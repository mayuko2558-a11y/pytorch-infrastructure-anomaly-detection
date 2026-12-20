
import torch

from models.autoencoder import Autoencoder

# Create the model
model = Autoencoder()

# Create a sample input with 6 features
sample = torch.randn(1, 6)

# Pass the input through the model
output = model(sample)

print("Input shape:", sample.shape)
print("Output shape:", output.shape)

print("\nInput:")
print(sample)

print("\nReconstructed output:")
print(output)
