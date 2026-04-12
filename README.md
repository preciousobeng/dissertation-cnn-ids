# CNN-Based Network Intrusion Detection System

A clean reimplementation of the machine learning experiments from my MSc Cybersecurity dissertation, submitted to Northumbria University Newcastle in September 2024.

**Dissertation title:** Human-Centric Cybersecurity: A Roadmap for Improved Cyber Resilience Using Machine Learning Methods  
**Author:** Precious Kweku Obeng, MSc  
**Submitted:** 26 September 2024 | Word count: 20,500

---

## Overview

This repository extends the CNN-based intrusion detection experiments from the dissertation (§3.6.7). The original experiment used a single day's traffic and three attack classes — submission deadlines constrain scope. This reimplementation runs the full datasets: all seven days of CICIDS2017, 717,578 rows, 12 attack classes. The result is a stronger and more complete picture of the architecture's real-world utility.

The architecture is a 1D Convolutional Neural Network applied to tabular network flow features. Two datasets are used: CICIDS2017 (12-class multiclass classification) and UNSW-NB15 (binary classification). Both are standard benchmarks in the network intrusion detection literature.

---

## Model Architecture

Each input sample is a 1D sequence of 50 selected features, reshaped to `(50, 1)` — treating the feature vector as a time-series-like input so the convolutional layer can extract local feature interactions.

| Layer | Configuration | Output Shape |
|---|---|---|
| Input | 50 features × 1 channel | (50, 1) |
| Conv1D | 32 filters, kernel size 3, ReLU | (48, 32) |
| Flatten | — | (1536,) |
| Dense | 64 units, ReLU | (64,) |
| Dense (output) | n_classes units, Softmax | (n_classes,) |

**Compiled with:** Adam optimiser, categorical cross-entropy loss, accuracy metric  
**Training:** batch size 32, up to 10 epochs, EarlyStopping patience=3 (restores best weights)  
**Class imbalance:** handled via `class_weight` — a memory-efficient alternative to SMOTE at this data scale

---

## Hyperparameters

| Parameter | Value |
|---|---|
| Random state | 42 |
| Test split | 20% |
| Feature selection (k) | 50 (SelectKBest / ANOVA F-statistic) |
| Epochs | 10 |
| Batch size | 32 |
| Early stopping patience | 3 |
| Conv filters | 32 |
| Conv kernel size | 3 |
| Dense units | 64 |
| Cross-validation folds | 5 (StratifiedKFold) |

---

## Datasets

### CICIDS2017

The CICIDS2017 dataset (Canadian Institute for Cybersecurity) covers a full week of network traffic across eight CSV files, encompassing 15 distinct traffic classes including various DoS variants, port scanning, brute-force attacks, and normal (BENIGN) traffic. The combined raw dataset runs to over 2.8 million rows.

**Preprocessing decisions:**

- BENIGN rows capped at 20,000 per file — BENIGN represents ~80% of raw data and would otherwise exhaust available RAM
- Files loaded sequentially with `gc.collect()` between each to avoid OOM
- Three ultra-rare attack classes removed before training due to severe gradient instability when assigned class weights:

| Removed Class | Sample Count | Reason |
|---|---|---|
| Heartbleed | 11 | Extreme rarity causes gradient instability |
| SQL Injection | 21 | Extreme rarity causes gradient instability |
| Infiltration | 36 | Extreme rarity causes gradient instability |

- Features with zero variance and infinite/NaN values removed before selection
- SelectKBest (ANOVA F-statistic) retains top 50 features
- **Final dataset: 717,578 rows across 12 classes**

### UNSW-NB15

The UNSW-NB15 dataset (University of New South Wales) provides network packet data with ground-truth labels for nine attack categories plus normal traffic.

- Official train/test split used directly — no manual splitting
- Binary classification: normal vs. attack
- No feature selection applied (matches original dissertation approach)
- No SMOTE — dataset is near-balanced; SMOTE degrades accuracy from ~98% to ~90% at this scale

---

## Results

### CICIDS2017 — 12-Class Classification

Overall accuracy: **98.06%** on 143,516 test samples across 7 days and 12 attack classes.

Training was stable across all 10 epochs. Validation loss decreased monotonically from 0.159 to 0.068 with no divergence. Early stopping restored weights from epoch 8 (best validation loss).

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| BENIGN | 0.998 | 0.927 | 0.961 | 32,000 |
| Bot | 0.338 | 1.000 | 0.505 | 393 |
| DDoS | 0.992 | 0.999 | 0.995 | 25,606 |
| DoS GoldenEye | 0.944 | 0.999 | 0.971 | 2,059 |
| DoS Hulk | 0.990 | 0.999 | 0.995 | 46,215 |
| DoS Slowhttptest | 0.978 | 0.992 | 0.985 | 1,100 |
| DoS slowloris | 0.934 | 0.987 | 0.960 | 1,159 |
| FTP-Patator | 0.950 | 0.991 | 0.970 | 1,588 |
| PortScan | 0.985 | 0.999 | 0.992 | 31,786 |
| SSH-Patator | 0.933 | 0.985 | 0.958 | 1,179 |
| Web Attack – Brute Force | 0.533 | 0.133 | 0.213 | 301 |
| Web Attack – XSS | 0.237 | 0.938 | 0.379 | 130 |
| **Macro avg** | **0.818** | **0.912** | **0.824** | 143,516 |
| **Weighted avg** | **0.986** | **0.981** | **0.982** | 143,516 |
| **Overall accuracy** | | | **98.06%** | 143,516 |

**Notes on weak classes:**

- **Web Attack – XSS:** High recall (0.938) but low precision (0.237) — the model flags most XSS samples but also misclassifies many benign or brute-force flows as XSS. HTTP-level attack patterns are difficult to separate using flow-level features.
- **Web Attack – Brute Force:** Opposite pattern — high precision (0.533) but the majority of samples are missed (recall 0.133). Limited training support (301 samples).
- **Bot:** Perfect recall (1.000) but low precision (0.338) — the model over-triggers on non-bot traffic with similar flow characteristics.

### UNSW-NB15 — Binary Classification

| Metric | Value |
|---|---|
| Overall accuracy | ~89–90% |
| Normal (recall) | High |
| Attack (recall) | High |
| Training epochs used | 10 (early stopping active) |
| SMOTE applied | No — near-balanced dataset |
| Data leakage | None — attack_cat column removed |

---

## Comparison with Dissertation Results — and a Correction

The original dissertation reported ~98% accuracy on both datasets. The CICIDS2017 figure holds up — and is actually stronger in this reimplementation. The UNSW-NB15 figure does not.

| | Dissertation (original) | This reimplementation |
|---|---|---|
| CICIDS2017 accuracy | ~98% (3 classes, 1 day) | **98.06% (12 classes, 7 days)** |
| UNSW-NB15 accuracy | ~98% (binary) | **~89–90% (binary)** |
| UNSW-NB15 data leakage | Yes (attack_cat retained) | No (attack_cat dropped) |
| CICIDS2017 scope | Tuesday file only | All 8 files, all 7 days |
| Rare class handling | Not addressed | Dropped (<200 samples) |
| Imbalance handling | class_weight | class_weight |

**What went wrong with UNSW-NB15 in the original:** The original script inadvertently retained the `attack_cat` column — a categorical string column encoded as a numeric input feature. Since `attack_cat` directly encodes the attack family (any non-zero value means attack), the model was effectively given the answer during training. This is a classic data leakage error and the source of the inflated 98% figure.

Removing `attack_cat` and retraining produces an honest result of ~89–90%. This is a strong result for binary intrusion detection, consistent with published literature on UNSW-NB15 with similar architectures. The 89–90% figure is the defensible one.

**On the CICIDS2017 result:** Going from one day and three classes to seven days and twelve classes while maintaining 98% accuracy is a stronger demonstration of the architecture's utility than the original narrow experiment. The reimplementation result is better than the dissertation claimed, not worse.

---

## Project Structure

    dissertation-cnn-ids/
    ├── config.py               # All hyperparameters in one place
    ├── train_cicids.py          # CICIDS2017 training script (12-class)
    ├── train_unsw.py            # UNSW-NB15 training script (binary)
    ├── src/
    │   ├── model.py             # CNN architecture
    │   ├── preprocessing.py     # Data loading, cleaning, feature selection, scaling
    │   └── evaluate.py          # Classification report, learning curves, 5-fold CV
    ├── data/                    # Dataset files (not committed — too large)
    ├── outputs/                 # Saved models, learning curve PNGs
    ├── notebooks/               # Exploratory notebooks
    └── requirements.txt

---

## Setup

**Requirements:** Python 3.10+, TensorFlow 2.16+, scikit-learn 1.4+, pandas 2.2+, numpy 1.26+, matplotlib 3.8+

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

No GPU required — the model runs on CPU only. Training time on a modern CPU:

- CICIDS2017 (717K rows, 10 epochs): ~8–9 minutes
- UNSW-NB15: under 2 minutes

### Data

Download datasets and place CSV files in `data/`:

- **CICIDS2017:** UNB CIC Datasets (ids-2017) — download the MachineLearningCSV folder (all 8 day files)
- **UNSW-NB15:** UNSW Research datasets — download the official train/test split CSVs

### Training

    # CICIDS2017 — 12-class classification
    python train_cicids.py

    # UNSW-NB15 — binary classification
    python train_unsw.py

---

## Conclusions

The CNN architecture from the dissertation is a viable intrusion detection model. The reimplementation demonstrates it generalises well across a much harder task than the original experiment tested.

**Where it works well:** Volumetric attacks (DoS/DDoS variants), port scanning, and brute-force login attacks all achieve F1 scores above 0.95. These attack types produce distinctive flow-level signatures that a Conv1D layer extracts effectively.

**Where it struggles:** HTTP-level attacks (Web Attack XSS, Web Attack Brute Force) are the genuine weakness. Flow-level features — packet counts, byte ratios, inter-arrival times — do not carry enough signal to separate these from normal web traffic. Payload inspection or sequence modelling (e.g. LSTM over packet sequences) would be needed to address this cleanly. That is a direction worth exploring but is out of scope for a faithful reproduction of a CNN-on-tabular-features approach.

**The data leakage lesson:** The `attack_cat` error in the original UNSW-NB15 experiment is the kind of mistake that is easy to miss when iterating quickly toward a deadline and the accuracy number looks good. The corrected 89–90% figure is still strong and consistent with the published literature — no need to inflate it.

---

## Further Research Directions

From dissertation §5.2:

- **Sequence modelling:** LSTM or Transformer over ordered packet sequences for application-layer attack detection
- **Federated learning:** Distributed IDS training without centralising raw network traffic
- **Adversarial robustness:** Testing CNN resilience against adversarial examples crafted to evade detection
- **Real-time deployment:** Integrating with network tap or SPAN port for live traffic classification
- **Multi-modal fusion:** Combining flow-level features with payload n-grams for hybrid detection

---

## Context

This code accompanies my MSc Cybersecurity dissertation. The dissertation's primary contribution is a human-centric cybersecurity roadmap (Chapter 4) — a five-step framework covering employee awareness, ML integration, patch management, low-code cloud platforms, and generative AI. The CNN experiments (§3.6.7) provide empirical grounding for the ML integration recommendation.

Supervisor: Professor Hamid Jahankhani, Northumbria University Newcastle.
