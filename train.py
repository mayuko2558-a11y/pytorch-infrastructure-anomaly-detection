
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models.autoencoder import Autoencoder

# 1. Load the preprocessed training data
# Importing preprocessing executes its data preparation code.
from src.preprocessing import X_train_tensor

# 2. Create the Autoencoder
model = Autoencoder()

# 3. Define the loss function
criterion = nn.MSELoss()

# 4. Define the optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# 5. Train the model
epochs = 100

for epoch in range(epochs):

    # Set model to training mode
    model.train()

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward pass
    reconstructed = model(X_train_tensor)

    # Calculate loss
    loss = criterion(
        reconstructed,
        X_train_tensor
    )

    # Backpropagation
    loss.backward()

    # Update model weights
    optimizer.step()

    # Display training progress
    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )

# 6. Save the trained model
models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(parents=True, exist_ok=True)
model_path = models_dir / "autoencoder.pth"

torch.save(
    model.state_dict(),
    model_path
)

print("\nTraining completed!")
print(f"Model saved successfully: {model_path}")
