import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

IMAGE_SIZE = (512, 512)
LABEL_MAP = {"NORMAL": -1, "PNEUMONIA": 1}


def load_image(path):
    with Image.open(path) as img:
        img = img.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8).reshape(-1)


def load_or_build_dataset(data_dir, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    dataset = {}
    for split in ["train", "val", "test"]:
        x_cache = os.path.join(cache_dir, f"X_{split}_512.npy")
        y_cache = os.path.join(cache_dir, f"y_{split}_512.npy")

        if not (os.path.exists(x_cache) and os.path.exists(y_cache)):
            paths, labels = [], []
            for cls_name, label in LABEL_MAP.items():
                cls_dir = os.path.join(data_dir, split, cls_name)
                for fname in sorted(os.listdir(cls_dir)):
                    if fname.lower().endswith((".jpeg", ".jpg", ".png")):
                        paths.append(os.path.join(cls_dir, fname))
                        labels.append(label)

            X = np.empty((len(paths), IMAGE_SIZE[0] * IMAGE_SIZE[1]), dtype=np.uint8)
            with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
                for i, arr in enumerate(executor.map(load_image, paths, chunksize=16)):
                    X[i] = arr
            np.save(x_cache, X)
            np.save(y_cache, np.asarray(labels, dtype=np.int8))

        dataset[split] = (np.load(x_cache, mmap_mode="r"), np.load(y_cache))
    return dataset


def compute_train_stats(X_train, cache_dir, batch_size=256):
    mean_path = os.path.join(cache_dir, "mean_512.npy")
    std_path = os.path.join(cache_dir, "std_512.npy")
    if os.path.exists(mean_path) and os.path.exists(std_path):
        return np.load(mean_path), np.load(std_path)

    n_samples, n_features = X_train.shape
    sum_x = np.zeros(n_features)
    sum_x2 = np.zeros(n_features)
    for start in range(0, n_samples, batch_size):
        batch = X_train[start:start + batch_size].astype(np.float32) / 255.0
        sum_x += batch.sum(axis=0, dtype=np.float64)
        sum_x2 += np.square(batch).sum(axis=0, dtype=np.float64)

    mean = sum_x / n_samples
    std = np.sqrt(np.maximum(sum_x2 / n_samples - mean ** 2, 0.0))
    std[std < 1e-6] = 1.0
    mean, std = mean.astype(np.float32), std.astype(np.float32)

    np.save(mean_path, mean)
    np.save(std_path, std)
    return mean, std


def preprocess_batch(X_batch, mean, std):
    X = X_batch.astype(np.float32)
    X *= 1.0 / 255.0
    X -= mean
    X /= std
    return X


def balanced_sample_weights(y):
    n = len(y)
    w_pos = n / (2.0 * np.sum(y == 1))
    w_neg = n / (2.0 * np.sum(y == -1))
    return np.where(y == 1, w_pos, w_neg).astype(np.float32)


class SoftMarginSVMSGD:
    def __init__(self, lambda_reg=1e-2, lr0=1e-3, lr_decay=5e-3, epochs=20,
                 batch_size=64, random_state=42):
        self.lambda_reg = lambda_reg
        self.lr0 = lr0
        self.lr_decay = lr_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y, mean, std):
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features, dtype=np.float32)
        self.b = 0.0
        sample_weights = balanced_sample_weights(y)
        step = 0

        for epoch in range(1, self.epochs + 1):
            indices = rng.permutation(n_samples)
            hinge_sum = 0.0

            for start in range(0, n_samples, self.batch_size):
                idx = indices[start:start + self.batch_size]
                X_b = preprocess_batch(X[idx], mean, std)
                y_b = y[idx].astype(np.float32)
                c_b = sample_weights[idx]

                margins = y_b * (X_b @ self.w + self.b)
                hinge_sum += float(np.sum(c_b * np.maximum(0.0, 1.0 - margins)))
                violated = margins < 1.0

                step += 1
                lr = self.lr0 / (1.0 + self.lr_decay * step)

                self.w *= 1.0 - lr * self.lambda_reg
                if np.any(violated):
                    coeff = c_b[violated] * y_b[violated]
                    self.w += lr * (coeff @ X_b[violated]) / len(idx)
                    self.b += lr * float(np.sum(coeff)) / len(idx)

            loss = 0.5 * self.lambda_reg * float(self.w @ self.w) + hinge_sum / n_samples
            print(f"Epoch {epoch:02d}/{self.epochs} | Loss: {loss:.4f}")
        return self

    def predict(self, X, mean, std, batch_size=256):
        preds = np.empty(X.shape[0], dtype=np.int8)
        for start in range(0, X.shape[0], batch_size):
            X_b = preprocess_batch(X[start:start + batch_size], mean, std)
            preds[start:start + batch_size] = np.where(X_b @ self.w + self.b >= 0, 1, -1)
        return preds


def compute_metrics(y_true, y_pred):
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == -1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == -1)))
    tn = int(np.sum((y_true == -1) & (y_pred == -1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y_true)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(lab_dir, "..", "data", "chest_xray")
    cache_dir = os.path.join(lab_dir, "..", "data", "cache_512")

    dataset = load_or_build_dataset(data_dir, cache_dir)
    X_train, y_train = dataset["train"]
    X_test, y_test = dataset["test"]
    mean, std = compute_train_stats(X_train, cache_dir)

    model = SoftMarginSVMSGD()
    t0 = time.perf_counter()
    model.fit(X_train, y_train, mean, std)
    train_time = time.perf_counter() - t0

    metrics = compute_metrics(y_test, model.predict(X_test, mean, std))
    print(f"Train time: {train_time:.2f}s")
    print(f"Test | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} "
          f"| F1: {metrics['f1']:.4f} | Acc: {metrics['accuracy']:.4f}")

    with open(os.path.join(lab_dir, "results_bai03.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "NumPy Soft-Margin SVM (SGD)",
                   "train_time_sec": round(train_time, 3),
                   "test_metrics": metrics}, f, indent=2)


if __name__ == "__main__":
    main()
