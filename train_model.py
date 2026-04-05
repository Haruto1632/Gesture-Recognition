"""
train_model.py
==============
Train a RandomForest or SVM classifier on ASL hand-landmark data.

Dataset: F:\archive\asl_landmarks_final.csv
  - 21 MediaPipe hand landmarks, each with (x, y, z) columns: x0..z20
  - 'label' column: A-Z letter strings

Outputs:
  models/gesture_clf.pkl    — best trained classifier
  models/label_encoder.pkl  — fitted LabelEncoder (int ↔ letter)
"""

import os
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ── Paths ────────────────────────────────────────────────────────────────────
DATASET_PATH = r"F:\archive\asl_landmarks_final.csv"
MODEL_DIR = r"models"
CLF_PATH = os.path.join(MODEL_DIR, "gesture_clf.pkl")
LE_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")


# ── Normalization ─────────────────────────────────────────────────────────────
def normalize_landmarks(xyz_array: np.ndarray) -> np.ndarray:
    """
    Normalize a (21, 3) landmark array to a 63-element feature vector.

    Steps:
      1. Subtract wrist (landmark 0) → translation invariant
      2. Divide by max absolute value → scale invariant, range [-1, 1]

    Parameters
    ----------
    xyz_array : np.ndarray, shape (21, 3)

    Returns
    -------
    np.ndarray, shape (63,)
    """
    arr = xyz_array.copy().astype(np.float64)
    # Step 1: wrist-relative
    arr -= arr[0]
    # Step 2: scale normalize
    max_val = np.max(np.abs(arr))
    if max_val > 1e-9:
        arr /= max_val
    return arr.flatten()


# ── Data loading ──────────────────────────────────────────────────────────────
def load_dataset(path: str):
    """Load CSV, normalize landmarks, encode labels."""
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"  Raw shape: {df.shape}")
    print(f"  Classes  : {sorted(df['label'].unique())}")

    # Build feature matrix: reshape each row into (21, 3) then normalize
    coord_cols = [f"{ax}{i}" for i in range(21) for ax in ("x", "y", "z")]
    # Verify columns exist
    missing = [c for c in coord_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing[:5]} ...")

    raw = df[coord_cols].values.reshape(-1, 21, 3)  # (N, 21, 3)
    X = np.array([normalize_landmarks(row) for row in raw])  # (N, 63)

    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)

    print(f"  Features : {X.shape}  |  Labels: {y.shape}")
    print(f"  Unique encoded labels: {np.unique(y)}")
    return X, y, le


# ── Training ──────────────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train):
    print("\n[1/2] Training RandomForestClassifier ...")
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    print(f"      Done in {time.time() - t0:.1f}s")
    return clf


def train_svm(X_train, y_train):
    print("\n[2/2] Training SVM (RBF kernel) ...")
    t0 = time.time()
    clf = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=False,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    print(f"      Done in {time.time() - t0:.1f}s")
    return clf


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(clf, X_test, y_test, le, name):
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'=' * 50}")
    print(f"  {name}  —  Test Accuracy: {acc * 100:.2f}%")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    return acc


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load
    X, y, le = load_dataset(DATASET_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")

    # Train
    rf = train_random_forest(X_train, y_train)
    svm = train_svm(X_train, y_train)

    # Evaluate
    rf_acc = evaluate(rf, X_test, y_test, le, "Random Forest")
    svm_acc = evaluate(svm, X_test, y_test, le, "SVM (RBF)")

    # Pick best
    if rf_acc >= svm_acc:
        best_clf, best_name = rf, "RandomForest"
    else:
        best_clf, best_name = svm, "SVM"

    print(f"\n[OK] Best model: {best_name}  (acc={max(rf_acc, svm_acc)*100:.2f}%)")

    # Save
    joblib.dump(best_clf, CLF_PATH, compress=3)
    joblib.dump(le, LE_PATH, compress=3)
    print(f"[OK] Classifier saved   -> {CLF_PATH}")
    print(f"[OK] LabelEncoder saved -> {LE_PATH}")

    # Quick sanity check
    sample = X_test[:1]
    pred_int = best_clf.predict(sample)[0]
    pred_letter = le.inverse_transform([pred_int])[0]
    true_letter = le.inverse_transform([y_test[0]])[0]
    print(f"\n  Sanity check — true: {true_letter}  |  predicted: {pred_letter}")


if __name__ == "__main__":
    main()
