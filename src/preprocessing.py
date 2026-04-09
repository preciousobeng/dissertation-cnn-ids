"""Shared preprocessing pipeline for CICIDS2017 and UNSW-NB15."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Replace inf with NaN, fill NaN with column mean (numeric only)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
    return df


def drop_zero_variance(X: pd.DataFrame) -> pd.DataFrame:
    return X.loc[:, X.var() > 0]


def encode_labels(y: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    le = LabelEncoder()
    return le.fit_transform(y), le


def select_features(X: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, SelectKBest]:
    selector = SelectKBest(f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    return X_selected, selector


def apply_smote(X: np.ndarray, y: np.ndarray, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X, y)


def scale_and_reshape(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    # Reshape to (samples, features, 1) for Conv1D
    X_train_r = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
    X_test_r  = X_test_scaled.reshape(X_test_scaled.shape[0],  X_test_scaled.shape[1],  1)
    return X_train_r, X_test_r, scaler


def load_cicids(paths: list, label_col: str = " Label") -> tuple[pd.DataFrame, pd.Series]:
    """Load and concatenate all CICIDS2017 day files."""
    frames = []
    for p in paths:
        print(f"  Loading {p.name}...")
        df = pd.read_csv(p, low_memory=False)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data.columns = data.columns.str.strip()
    label_col = label_col.strip()
    X = data.drop(columns=[label_col])
    y = data[label_col].str.strip()
    X = X.select_dtypes(include=[np.number])
    return X, y


def load_unsw(train_path, test_path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load UNSW-NB15 using the official train/test split."""
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)

    drop_cols = ['id', 'attack_cat']
    label_col = 'label'

    for df in (train, test):
        # Encode any remaining object columns (e.g. proto, service, state)
        for col in df.select_dtypes(include='object').columns:
            if col not in drop_cols + [label_col]:
                df[col] = pd.Categorical(df[col]).codes

    X_train = train.drop(columns=[c for c in drop_cols + [label_col] if c in train.columns])
    y_train = train[label_col]
    X_test  = test.drop(columns=[c for c in drop_cols + [label_col] if c in test.columns])
    y_test  = test[label_col]

    X_train = clean_dataframe(X_train.copy())
    X_test  = clean_dataframe(X_test.copy())

    return X_train, y_train, X_test, y_test
