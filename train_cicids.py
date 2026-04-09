"""
Train CNN on CICIDS2017 — all 7 day files combined.
Reproduces dissertation §3.7.1–3.7.6 (CICIDS2017 experiment).

Memory-efficient version: loads files one at a time, caps BENIGN rows to
avoid OOM, and uses class_weight instead of SMOTE (SMOTE on 15 classes
across ~2M rows requires ~8GB+ RAM).

Rare-class filter: classes with fewer than MIN_CLASS_SAMPLES total rows are
dropped before training. This removes Heartbleed (~11), SQL Injection (~21),
and Infiltration (~36) which cause loss spikes and meaningless macro metrics.
"""

import sys
import gc
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, accuracy_score

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))

import config
from src.model import build_cnn, get_callbacks
from src.evaluate import save_learning_curves

# Cap benign rows per file — BENIGN dominates (~80% of dataset) and
# causes SMOTE to explode. 20k per file keeps it representative.
BENIGN_CAP_PER_FILE = 20_000

# Drop classes with fewer than this many total samples across all files.
# Heartbleed (~11), SQL Injection (~21), Infiltration (~36) cause extreme
# gradient spikes via class_weight and produce meaningless per-class metrics.
MIN_CLASS_SAMPLES = 200


def load_cicids_capped(paths):
    frames = []
    for p in paths:
        print(f"  Loading {p.name}...")
        df = pd.read_csv(p, low_memory=False)
        df.columns = df.columns.str.strip()
        df['Label'] = df['Label'].str.strip()
        # Cap benign rows to save RAM
        benign = df[df['Label'] == 'BENIGN']
        attacks = df[df['Label'] != 'BENIGN']
        if len(benign) > BENIGN_CAP_PER_FILE:
            benign = benign.sample(BENIGN_CAP_PER_FILE, random_state=42)
        frames.append(pd.concat([benign, attacks], ignore_index=True))
        del df
        gc.collect()

    data = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    X = data.drop(columns=['Label']).select_dtypes(include=[np.number])
    y = data['Label']
    return X, y


def main():
    print("\n[1/5] Loading CICIDS2017 (memory-capped)...")
    X_raw, y_raw = load_cicids_capped(config.CICIDS_FILES)
    print(f"  Total rows: {len(X_raw):,}  Features: {X_raw.shape[1]}")
    print(f"  Class distribution:\n{y_raw.value_counts().to_string()}")

    # Drop ultra-rare classes that destabilise training
    class_counts = y_raw.value_counts()
    rare = class_counts[class_counts < MIN_CLASS_SAMPLES].index.tolist()
    if rare:
        print(f"\n  Dropping rare classes (< {MIN_CLASS_SAMPLES} samples): {rare}")
        mask = ~y_raw.isin(rare)
        X_raw = X_raw[mask]
        y_raw = y_raw[mask]
        print(f"  Rows after filter: {len(X_raw):,}")

    print("\n[2/5] Cleaning + encoding...")
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns
    X_raw[numeric_cols] = X_raw[numeric_cols].replace([np.inf, -np.inf], np.nan)
    X_raw[numeric_cols] = X_raw[numeric_cols].fillna(X_raw[numeric_cols].mean())
    X_raw = X_raw.loc[:, X_raw.var() > 0]

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    num_classes = len(le.classes_)
    print(f"  Classes ({num_classes}): {list(le.classes_)}")

    print("\n[3/5] Feature selection (SelectKBest k=50)...")
    selector = SelectKBest(f_classif, k=config.K_BEST)
    X_sel = selector.fit_transform(X_raw.values, y_enc)
    del X_raw
    gc.collect()

    print("\n[4/5] Train/test split + scale...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_sel, y_enc, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y_enc
    )

    # Use class_weight instead of SMOTE — avoids OOM on 15-class imbalanced data
    class_weights = compute_class_weight('balanced', classes=np.unique(y_enc), y=y_enc)
    class_weight_dict = dict(zip(np.unique(y_enc), class_weights))

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).reshape(-1, config.K_BEST, 1)
    X_test_s  = scaler.transform(X_test).reshape(-1, config.K_BEST, 1)

    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_cat  = tf.keras.utils.to_categorical(y_test,  num_classes)

    print("\n[5/5] Training CNN...")
    model = build_cnn(config.K_BEST, num_classes, config.CONV_FILTERS,
                      config.CONV_KERNEL, config.DENSE_UNITS)
    model.summary()

    history = model.fit(
        X_train_s, y_train_cat,
        validation_data=(X_test_s, y_test_cat),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=get_callbacks(patience=3),
    )

    print("\nEvaluating...")
    y_pred = np.argmax(model.predict(X_test_s), axis=1)
    print(f"\n{'='*60}\n CICIDS2017 Results\n{'='*60}")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=3))
    print(f"  Overall accuracy: {accuracy_score(y_test, y_pred):.4f}")

    save_learning_curves(history, "CICIDS2017", config.PLOTS_DIR / "cicids2017_curves.png")
    model.save(config.MODELS_DIR / "cicids2017_cnn.keras")


if __name__ == "__main__":
    main()
