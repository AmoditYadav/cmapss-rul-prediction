# Turbofan Engine RUL Prediction using a Conv-LSTM Model

This project presents a deep learning model for predicting the Remaining Useful Life (RUL) of turbofan jet engines using the NASA CMAPSS FD004 dataset. The goal is to build a reliable predictive maintenance model that can forecast the number of operational cycles an engine has left before failure.

The solution is implemented in a Google Colab notebook, leveraging a T4 GPU for efficient training.

---

## Key Features

### Complex Dataset
- Utilizes the FD004 subset, which is the most challenging of the CMAPSS datasets.
- Includes multiple operating conditions and fault modes.

### Data Preprocessing
- **Operating Condition Clustering**: Uses KMeans to group engine operational settings into clusters, which are fed into the model as embeddings.
- **Per-Condition Normalization**: Applies StandardScaler on a per-cluster basis to normalize sensor readings across different operational states.
- **RUL Capping**: Caps the RUL target at a maximum value (e.g., 125 cycles) to prevent penalization for predictions on engines far from failure.

---

## Hybrid Model Architecture

- **1D Convolutional Block**: Acts as a feature extractor and noise filter on time-series sensor data.
- **2-Layer LSTM Block**: Learns long-term temporal dependencies and degradation patterns.
- **Regression Head**: Predicts the final RUL value, incorporating an embedding layer for operating conditions.

---

## Advanced Training Strategy

- **AdamW Optimizer**: Used for its improved weight decay implementation.
- **OneCycleLR Scheduler**: Applies a learning rate schedule with warm-up and annealing phases for faster, more stable convergence.
- **Gradient Clipping**: Prevents exploding gradients during training.
- **Freeze-Unfreeze Tuning**: Freezes condition embeddings early to stabilize training before fine-tuning all parameters.

---

## Dataset: CMAPSS FD004

The Commercial Modular Aero-Propulsion System Simulation (CMAPSS) dataset contains simulated time-series data for turbofan engines. Each engine starts with an unknown degree of initial wear and operates until failure.

### FD004 Subset
- Includes data from engines running under six different operating conditions.
- Presents a complex, multi-regime prediction challenge.

### Data Structure
Each engine's data consists of a multivariate time series with:
- 3 operational setting inputs
- 21 sensor readings

The task is to predict the number of remaining operational cycles at any given point in the engine's life.

---

## Model Architecture Overview

```text
Input Sequence (Sensor Readings + Op. Conditions)
       |
+----------------------+
|  1D Conv Block       |  (Feature Extraction / Denoising)
+----------------------+
       |
+----------------------+
|  2-Layer LSTM        |  (Temporal Pattern Learning)
+----------------------+
       |
+----------------------+
|  Regression Head     |  (Final RUL Prediction)
| (with Op. Condition  |
|      Embedding)      |
+----------------------+
       |
   Predicted RUL
