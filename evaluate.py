
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from models.autoencoder import Autoencoder
from src.preprocessing import (
    X_train_tensor,
    X_test_tensor,
    y_test_tensor
)


# --------------------------------------------------
# Step 1: Load the trained Autoencoder
# --------------------------------------------------

model = Autoencoder()

model.load_state_dict(
    torch.load(
        "models/autoencoder.pth",
        map_location="cpu"
    )
)

model.eval()

print("Trained model loaded successfully!")


# --------------------------------------------------
# Step 2: Calculate reconstruction errors
# for normal training data
# --------------------------------------------------

with torch.no_grad():

    train_reconstructed = model(X_train_tensor)

    train_errors = torch.mean(
        (X_train_tensor - train_reconstructed) ** 2,
        dim=1
    )


# --------------------------------------------------
# Step 3: Calculate the anomaly threshold
# --------------------------------------------------

threshold = torch.quantile(train_errors, 0.95).item()

print(f"\nAnomaly threshold: {threshold:.6f}")


# --------------------------------------------------
# Step 4: Calculate reconstruction errors
# for test data
# --------------------------------------------------

with torch.no_grad():

    test_reconstructed = model(X_test_tensor)

    test_errors = torch.mean(
        (X_test_tensor - test_reconstructed) ** 2,
        dim=1
    )


# --------------------------------------------------
# Step 5: Predict normal or anomaly
# --------------------------------------------------

predictions = (test_errors > threshold).int()

print("\nPredictions completed!")


# --------------------------------------------------
# Step 6: Compare predictions with actual labels
# --------------------------------------------------

y_true = y_test_tensor.cpu().numpy()
y_pred = predictions.cpu().numpy()


# --------------------------------------------------
# Step 7: Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(y_true, y_pred)


# --------------------------------------------------
# Step 8: Display results
# --------------------------------------------------

print("\n========== Evaluation Results ==========")

print(f"Threshold: {threshold:.6f}")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nEvaluation completed!")


# --------------------------------------------------
# Step 9: Visualize reconstruction errors
# --------------------------------------------------

# Convert tensors into NumPy arrays
test_errors_np = test_errors.cpu().numpy()

# Separate normal and anomaly records
normal_indices = np.where(y_true == 0)[0]
anomaly_indices = np.where(y_true == 1)[0]

# Create the graph
plt.figure(figsize=(12, 6))

# Plot normal records
plt.scatter(
    normal_indices,
    test_errors_np[normal_indices],
    label="Normal",
    color="green",
    alpha=0.7
)

# Plot anomaly records
plt.scatter(
    anomaly_indices,
    test_errors_np[anomaly_indices],
    label="Anomaly",
    color="red",
    alpha=0.7
)

# Draw threshold line
plt.axhline(
    y=threshold,
    color="blue",
    linestyle="--",
    label=f"Threshold ({threshold:.4f})"
)

# Add labels and title
plt.xlabel("Test Record Index")
plt.ylabel("Reconstruction Error")
plt.title("Autoencoder Anomaly Detection - Reconstruction Errors")

plt.legend()
plt.grid(True)

# Display graph
plt.tight_layout()
plt.show()

# --------------------------------------------------
# Step 10: Visualize errors with logarithmic scale
# --------------------------------------------------

plt.figure(figsize=(12, 6))

plt.scatter(
    normal_indices,
    test_errors_np[normal_indices],
    label="Normal",
    color="green",
    alpha=0.7
)

plt.scatter(
    anomaly_indices,
    test_errors_np[anomaly_indices],
    label="Anomaly",
    color="red",
    alpha=0.7
)

plt.axhline(
    y=threshold,
    color="blue",
    linestyle="--",
    label=f"Threshold ({threshold:.4f})"
)

# Use logarithmic scale
plt.yscale("symlog", linthresh=0.1)

plt.xlabel("Test Record Index")
plt.ylabel("Reconstruction Error (Log Scale)")
plt.title("Anomaly Detection - Logarithmic Reconstruction Errors")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()