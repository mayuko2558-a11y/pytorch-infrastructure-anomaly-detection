
from pathlib import Path

import torch
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from models.autoencoder import Autoencoder
from src.preprocessing import X_test_tensor, y_test_tensor

# 1. Load the trained model
model = Autoencoder()

model.load_state_dict(
    torch.load(
        Path(__file__).resolve().parent / "models" / "autoencoder.pth",
        map_location="cpu"
    )
)

model.eval()

# 2. Calculate reconstruction errors
with torch.no_grad():

    reconstructed = model(X_test_tensor)

    reconstruction_errors = torch.mean(
        (X_test_tensor - reconstructed) ** 2,
        dim=1
    )

# 3. Separate normal and anomalous test records
normal_indices = np.where(
    y_test_tensor.numpy() == 0
)[0]

anomaly_indices = np.where(
    y_test_tensor.numpy() == 1
)[0]

# 4. Divide normal records into threshold-calibration
#    and evaluation groups
calibration_indices, evaluation_normal_indices = train_test_split(
    normal_indices,
    test_size=0.5,
    random_state=42
)

# 5. Calculate threshold using normal calibration records
normal_errors = reconstruction_errors[calibration_indices]

threshold = torch.quantile(normal_errors, 0.95).item()

print("Anomaly threshold:", threshold)

# 6. Build final evaluation dataset
evaluation_indices = np.concatenate([
    evaluation_normal_indices,
    anomaly_indices
])

evaluation_errors = reconstruction_errors[evaluation_indices]
y_true = y_test_tensor[evaluation_indices].numpy()

# 7. Predict anomalies
y_pred = (
    evaluation_errors > threshold
).int().numpy()

# 8. Evaluate model performance
print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )
)

# 9. Show detection results
print("\nActual anomalies:", int(y_true.sum()))
print("Predicted anomalies:", int(y_pred.sum()))
