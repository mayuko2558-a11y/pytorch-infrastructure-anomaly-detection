
from pathlib import Path

import pandas as pd
import torch
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 1. Load CSV
data_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_metrics.csv"
df = pd.read_csv(data_path)

# 2. Select input features
features = [
    "cpu_utilization",
    "memory_utilization",
    "network_rx_bytes",
    "network_tx_bytes",
    "response_time_ms",
    "error_rate"
]

X = df[features]
y = df["is_anomaly"]

# 3. Select only normal records for training
normal_indices = np.where(y == 0)[0]

train_indices, _ = train_test_split(
    normal_indices,
    test_size=0.2,
    random_state=42
)

# 4. Fit scaler using normal training data only
scaler = StandardScaler()
scaler.fit(X.iloc[train_indices])

# 5. Transform all records using the same scaler
X_scaled = scaler.transform(X)

# 6. Create training and testing datasets
X_train = X_scaled[train_indices]

test_indices = np.setdiff1d(
    np.arange(len(df)),
    train_indices
)

X_test = X_scaled[test_indices]
y_test = y.iloc[test_indices].to_numpy()

# 7. Convert to PyTorch tensors
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_test_tensor = torch.tensor(
    y_test,
    dtype=torch.long
)

print("Training tensor:", X_train_tensor.shape)
print("Testing tensor:", X_test_tensor.shape)
print("Normal training records:", len(X_train_tensor))
print("Normal test records:", (y_test_tensor == 0).sum().item())
print("Anomaly test records:", (y_test_tensor == 1).sum().item())
