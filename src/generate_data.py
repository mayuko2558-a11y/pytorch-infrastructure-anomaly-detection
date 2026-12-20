
from pathlib import Path

import numpy as np
import pandas as pd

# 1. Generate synthetic ECS metrics
np.random.seed(42)

num_samples = 1000

timestamps = pd.date_range(
    start="2026-12-01",
    periods=num_samples,
    freq="5min"
)

# 2. Generate normal infrastructure metrics
cpu = np.random.normal(40, 10, num_samples)
memory = np.random.normal(60, 8, num_samples)

network_rx = np.random.normal(120000, 20000, num_samples)
network_tx = np.random.normal(85000, 15000, num_samples)

response_time = np.random.normal(120, 20, num_samples)
error_rate = np.random.normal(0.5, 0.2, num_samples)

running_tasks = np.full(num_samples, 3)
desired_tasks = np.full(num_samples, 3)

# 3. Introduce abnormal behavior
anomaly_indices = np.random.choice(
    num_samples,
    size=50,
    replace=False
)

cpu[anomaly_indices] = np.random.uniform(
    85, 100, len(anomaly_indices)
)

memory[anomaly_indices] = np.random.uniform(
    85, 100, len(anomaly_indices)
)

response_time[anomaly_indices] = np.random.uniform(
    400, 1000, len(anomaly_indices)
)

error_rate[anomaly_indices] = np.random.uniform(
    5, 20, len(anomaly_indices)
)

# 4. Create anomaly labels
is_anomaly = np.zeros(num_samples, dtype=int)
is_anomaly[anomaly_indices] = 1

# 5. Create a Pandas DataFrame
df = pd.DataFrame({
    "timestamp": timestamps,
    "cpu_utilization": cpu,
    "memory_utilization": memory,
    "network_rx_bytes": network_rx,
    "network_tx_bytes": network_tx,
    "running_tasks": running_tasks,
    "desired_tasks": desired_tasks,
    "response_time_ms": response_time,
    "error_rate": error_rate,
    "is_anomaly": is_anomaly
})

# 6. Save the data as a CSV file
data_dir = Path(__file__).resolve().parents[1] / "data"
data_dir.mkdir(parents=True, exist_ok=True)
output_path = data_dir / "synthetic_metrics.csv"
df.to_csv(output_path, index=False)

print("Synthetic ECS metrics generated successfully!")
print(f"Saved to: {output_path}")
print(df.head())
print(f"\nTotal records: {len(df)}")
print(f"Anomalies: {df['is_anomaly'].sum()}")
