# Deep Learning — Midterm Exam (UTS)
**Course:** DTSC6007001 — Deep Learning (4th Semester)  
**Student:** Frederick Allensius · NIM 2802405030  

---

## Overview

This repository contains solutions for **Variant B** of the Deep Learning midterm exam, covering two core deep learning tasks:

| # | Task | Technique | Result |
|---|------|-----------|--------|
| 1B | Used-car price regression | ANN (Keras Sequential) | MAE ≈ $1,230 · R² ≈ 0.915 |
| 2B | Cherry-leaf disease classification | CNN (AlexNet from scratch) | 5-class, CPU-trained |

---

## Problem 1B — Used Car Price Regression

**Notebook:** [`1/1B_2802405030_Frederick Allensius.ipynb`](1/1B_2802405030_Frederick%20Allensius.ipynb)

### Objective
Predict the `selling_price` (USD) of used cars using an Artificial Neural Network built with Keras.

### Dataset
- **File:** `1B.parquet` — 2,000 rows
- **Target:** `selling_price`
- **Key preprocessing steps:**
  - Dropped 2 null targets and an outlier year (`3011`)
  - Removed physically invalid value (`max_power = -100`)
  - Parsed `mileage` and `torque` columns from string to float using regex
  - Dropped non-predictive columns (`Sales_ID`, `City`, `State or Province`)
  - One-hot encoded remaining categorical features
  - Applied `StandardScaler` independently to features (X) and target (y)
  - Train / Validation / Test split: **70 : 10 : 20**

### Models

**Baseline**
```
Dense(2 × n_features, relu) × 2 → Dense(1, linear)
Optimizer: Adam(lr=1e-3) | Epochs: 25
```

**Modified**
```
Dense(256, relu) → Dropout(0.2) → Dense(128, relu) → Dropout(0.2) → Dense(64, relu) → Dense(1, linear)
Optimizer: Adam(lr=1e-3) | EarlyStopping(patience=7) | Epochs: 40
```

### Results

| Model | Test MAE | Test R² |
|-------|----------|---------|
| Baseline | ~$1,230 | ~0.915 |
| Modified | ~$1,330 | ~0.903 |

The baseline outperforms the modified model — the dataset is clean and relatively small (~2k rows), so `Dropout` + `EarlyStopping` caused mild underfitting rather than improved generalization.

---

## Problem 2B — Cherry Leaf Disease Classification

**Notebook:** [`2/2B_2802405030_Frederick Allensius.ipynb`](2/2B_2802405030_Frederick%20Allensius.ipynb)

### Objective
Classify cherry leaf images into 5 disease categories using a manually implemented AlexNet CNN.

### Dataset
- **Total:** ~3,642 RGB images (1000 × 800 px), 5 classes
- **Classes:**

| Class | Count |
|-------|-------|
| Cherry Leaf Scorch | 1,101 |
| Cherry Purple Leaf Spot | 987 |
| Cherry Brown Spot | 614 |
| Cherry Normal Leaf | 500 |
| Cherry Shot Hole Disease | 440 |

- **Split:** 70 % train · 15 % val · 15 % test (via `shutil.copy`)
- **Input:** Resized to 224 × 224, normalized to [0, 1]

### Architecture — AlexNet (manual, no pretrained weights)

```
Input (224×224×3)
→ Conv2D(96, 11×11, stride=4) → MaxPool(3×3, stride=2)
→ Conv2D(256, 5×5, same) → MaxPool(3×3, stride=2)
→ Conv2D(384, 3×3, same)
→ Conv2D(384, 3×3, same)
→ Conv2D(256, 3×3, same) → MaxPool(3×3, stride=2)
→ Flatten
→ Dense(4096, relu) → Dropout(0.5)
→ Dense(4096, relu) → Dropout(0.5)
→ Dense(5, softmax)
```

### Training Strategy

**Baseline** — raw AlexNet, Adam(lr=1e-4), 5 epochs  
**Modified** — + `BatchNormalization` after each Conv layer + class weights to address imbalance (2.5× between majority and minority class), 8 epochs

Class weights formula:
```
weight_i = total_samples / (num_classes × count_i)
```

> **Note:** Training ran on CPU only (TensorFlow 2.21.0 on Windows native does not support GPU via CUDA). Epoch counts were reduced accordingly.

---

## Requirements

```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn jupyter Pillow
```

**Environment:**
- Python 3.13.7
- TensorFlow 2.21.0
- Windows 11 (CPU-only training)

## How to Run

```bash
# Launch Jupyter
jupyter notebook

# Or execute a specific notebook and overwrite output
jupyter nbconvert --to notebook --execute "1/1B_2802405030_Frederick Allensius.ipynb" --output "1B.ipynb"
jupyter nbconvert --to notebook --execute "2/2B_2802405030_Frederick Allensius.ipynb" --output "2B.ipynb"
```

---

## Repository Structure

```
.
├── README.md
├── 1/
│   ├── 1B_2802405030_Frederick Allensius.ipynb   ← ANN regression notebook
│   └── 1B_2802405030_Frederick Allensius.pdf     ← PDF export
└── 2/
    ├── 2B_2802405030_Frederick Allensius.ipynb   ← AlexNet CNN notebook
    └── 2B_2802405030_Frederick Allensius.pdf     ← PDF export
```
