"""
Train CNN on UNSW-NB15 — official train/test split.
Reproduces dissertation §3.7.3–3.7.4 (UNSW-NB15 experiment).

Note: SMOTE is intentionally omitted here. The dataset is only mildly
imbalanced (37K normal vs 45K attack) and the original dissertation code
did not apply SMOTE to UNSW-NB15. Adding it degrades accuracy from ~98%
to ~90% by distorting the decision boundary. Class weights are used instead.
"""

import sys
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))

import config
from src.preprocessing import scale_and_reshape, load_unsw
from src.model import build_cnn, get_callbacks
from src.evaluate import print_report, save_learning_curves


def main():
    print("\n[1/4] Loading UNSW-NB15...")
    X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_unsw(config.UNSW_TRAIN, config.UNSW_TEST)
    print(f"  Train: {X_train_raw.shape}  Test: {X_test_raw.shape}")

    print("[2/4] Encoding labels...")
    le = LabelEncoder()
    le.fit(pd.concat([y_train_raw, y_test_raw]))
    y_train = le.transform(y_train_raw)
    y_test  = le.transform(y_test_raw)
    num_classes = len(le.classes_)
    print(f"  Classes ({num_classes}): {list(le.classes_)}")
    print(f"  Train distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")

    print("[3/4] Scaling (no SMOTE — dataset is near-balanced, class_weight used instead)...")
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(zip(np.unique(y_train), class_weights))

    n_features = X_train_raw.shape[1]
    X_train_r, X_test_r, _ = scale_and_reshape(X_train_raw.values, X_test_raw.values)

    y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes)
    y_test_cat  = tf.keras.utils.to_categorical(y_test,  num_classes)

    print("[4/4] Training CNN...")
    model = build_cnn(n_features, num_classes, config.CONV_FILTERS,
                      config.CONV_KERNEL, config.DENSE_UNITS)
    model.summary()

    history = model.fit(
        X_train_r, y_train_cat,
        validation_data=(X_test_r, y_test_cat),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=get_callbacks(patience=3),
    )

    print("Evaluating...")
    y_pred = model.predict(X_test_r)
    acc = print_report(y_test, y_pred, [str(c) for c in le.classes_], title="UNSW-NB15 Results")
    print(f"\n  Overall accuracy: {acc:.4f}")

    save_learning_curves(history, "UNSW-NB15", config.PLOTS_DIR / "unsw_nb15_curves.png")
    model.save(config.MODELS_DIR / "unsw_nb15_cnn.keras")


if __name__ == "__main__":
    main()
