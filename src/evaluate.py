"""Evaluation utilities — classification report, learning curves, cross-validation."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import tensorflow as tf


def print_report(y_true: np.ndarray, y_pred_probs: np.ndarray, class_names: list, title: str = ""):
    y_pred = np.argmax(y_pred_probs, axis=1)
    if title:
        print(f"\n{'='*60}")
        print(f" {title}")
        print('='*60)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
    return accuracy_score(y_true, y_pred)


def save_learning_curves(history, title: str, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history['accuracy'],     label='Train')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title(f'{title} — Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()

    axes[1].plot(history.history['loss'],     label='Train')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title(f'{title} — Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def cross_validate(X: np.ndarray, y: np.ndarray, build_fn, num_classes: int,
                   n_splits: int = 5, epochs: int = 10, batch_size: int = 32,
                   random_state: int = 42) -> list[float]:
    """5-fold stratified cross-validation matching the dissertation setup."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
        print(f"  Fold {fold}/{n_splits}...")
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr).reshape(-1, X_tr.shape[1], 1)
        X_te_s = scaler.transform(X_te).reshape(-1, X_te.shape[1], 1)

        y_tr_cat = tf.keras.utils.to_categorical(y_tr, num_classes)

        model = build_fn()
        model.fit(X_tr_s, y_tr_cat, epochs=epochs, batch_size=batch_size, verbose=0)

        y_pred = np.argmax(model.predict(X_te_s, verbose=0), axis=1)
        scores.append(accuracy_score(y_te, y_pred))

    return scores
