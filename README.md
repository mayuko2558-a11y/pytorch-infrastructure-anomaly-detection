
# PyTorch Infrastructure Anomaly Detection

## Project Overview

An end-to-end deep learning project that detects abnormal infrastructure behavior using a PyTorch-based Autoencoder.

The model learns normal infrastructure patterns and identifies potential anomalies through reconstruction errors.

## Technology Stack

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Model Architecture

    Input Layer (6 features)
            |
    Encoder Layer (4 neurons)
            |
    Latent Space (2 neurons)
            |
    Decoder Layer (4 neurons)
            |
    Output Layer (6 features)

- Activation function: ReLU
- Loss function: Mean Squared Error (MSE)
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 100
- Trainable parameters: 80

## Dataset

The project uses 1,000 synthetic AWS ECS-like
infrastructure metric records.

Input features:

- CPU utilization
- Memory utilization
- Network received bytes
- Network transmitted bytes
- Response time
- Error rate

Dataset distribution:

| Dataset | Normal | Anomaly |
|---|---:|---:|
| Training | 760 | 0 |
| Testing | 190 | 50 |

## Machine Learning Pipeline

1. Generate synthetic infrastructure metrics.
2. Split training and testing datasets.
3. Standardize features using StandardScaler.
4. Train the Autoencoder on normal records.
5. Calculate reconstruction errors.
6. Determine the 95th-percentile anomaly threshold.
7. Predict anomalies.
8. Evaluate and visualize model performance.

## Evaluation Results

Results from a synthetic test run:

| Metric | Score |
|---|---:|
| Accuracy | 93.75% |
| Precision | 76.92% |
| Recall | 100% |
| F1-score | 86.96% |

Confusion Matrix:

    [[175, 15],
     [  0, 50]]

The model detected all 50 synthetic anomalies
with 15 false-positive predictions.

## Installation

Install dependencies:

    pip install torch numpy pandas scikit-learn matplotlib

## Usage

Run the following commands from the project root.

Generate synthetic data:

    python src/generate_data.py

Test the model architecture:

    python test_model.py

Train the model:

    python train.py

Evaluate the trained model:

    python evaluate.py

## Limitations

- The model was evaluated using synthetic data.
- Injected anomalies are intentionally pronounced.
- Real-world detection performance has not been validated.
- The model evaluates individual records rather than time sequences.

## Future Improvements

- Introduce a separate validation dataset.
- Optimize the anomaly detection threshold.
- Compare performance with Isolation Forest.
- Develop a FastAPI inference endpoint.
- Improve model reproducibility and automated testing.

![alt text](image.png)