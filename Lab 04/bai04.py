import json
import os
import time

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from bai03 import balanced_sample_weights, compute_train_stats, load_or_build_dataset, preprocess_batch


def train_sgd_svm(X, y, mean, std, alpha=1e-2, epochs=20, batch_size=64, random_state=42):
    clf = SGDClassifier(loss="hinge", penalty="l2", alpha=alpha, learning_rate="optimal",
                        average=True, random_state=random_state)
    classes = np.array([-1, 1])
    sample_weights = balanced_sample_weights(y)
    rng = np.random.default_rng(random_state)

    for epoch in range(1, epochs + 1):
        indices = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            idx = indices[start:start + batch_size]
            clf.partial_fit(preprocess_batch(X[idx], mean, std), y[idx],
                            classes=classes, sample_weight=sample_weights[idx])
        print(f"Epoch {epoch:02d}/{epochs}", flush=True)
    return clf


def predict(clf, X, mean, std, batch_size=256):
    return np.concatenate([clf.predict(preprocess_batch(X[s:s + batch_size], mean, std))
                           for s in range(0, X.shape[0], batch_size)])


def evaluate(y_true, y_pred):
    return {"precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred)}


def main():
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(lab_dir, "..", "data", "chest_xray")
    cache_dir = os.path.join(lab_dir, "..", "data", "cache_512")

    dataset = load_or_build_dataset(data_dir, cache_dir)
    X_train, y_train = dataset["train"]
    X_test, y_test = dataset["test"]
    mean, std = compute_train_stats(X_train, cache_dir)

    t0 = time.perf_counter()
    clf = train_sgd_svm(X_train, y_train, mean, std)
    train_time = time.perf_counter() - t0
    result = {"model": "sklearn SGDClassifier (Averaged Hinge)",
              "train_time_sec": round(train_time, 3),
              "test_metrics": evaluate(y_test, predict(clf, X_test, mean, std))}

    with open(os.path.join(lab_dir, "results_bai04.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    bai03_path = os.path.join(lab_dir, "results_bai03.json")
    rows = []
    if os.path.exists(bai03_path):
        with open(bai03_path, encoding="utf-8") as f:
            rows.append(json.load(f))
    rows.append(result)

    print(f"\n{'Model':<42} | {'Prec':>7} | {'Recall':>7} | {'F1':>7} | {'Acc':>7} | {'Time (s)':>9}")
    print("-" * 96)
    for r in rows:
        m = r["test_metrics"]
        print(f"{r['model']:<42} | {m['precision']:>7.4f} | {m['recall']:>7.4f} | "
              f"{m['f1']:>7.4f} | {m['accuracy']:>7.4f} | {r['train_time_sec']:>9.2f}")


if __name__ == "__main__":
    main()
