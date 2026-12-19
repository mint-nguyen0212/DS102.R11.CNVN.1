from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def design(X):
    return np.c_[np.ones(len(X)), X]


class LinearRegressionScratch:
    def fit(self, X, y):
        self.beta = np.linalg.lstsq(design(X), y, rcond=None)[0]
        return self

    def predict(self, X):
        return design(X) @ self.beta


def metrics(y, pred):
    e = y - pred
    mse = np.mean(e**2)
    return np.mean(abs(e)), mse, np.sqrt(mse), 1 - mse / np.var(y)


df = pd.read_csv(Path(__file__).with_name("forestfires.csv"))
idx = np.random.RandomState(42).permutation(len(df))
n = int(0.8 * len(df))
train, test = idx[-n:], idx[:-n]
X, y = df.drop(columns="area"), df.area.to_numpy()
X_train = pd.get_dummies(X.iloc[train], dtype=float)
X_test = pd.get_dummies(X.iloc[test], dtype=float).reindex(columns=X_train.columns, fill_value=0)
y_train, y_test = y[train], y[test]

print("Shape:", df.shape, "Missing:", df.isna().sum().sum(), "Duplicates:", df.duplicated().sum())
print(df.describe().T.reindex(df.columns)[["mean", "std", "min", "50%", "max"]].assign(dtype=df.dtypes).round(2))
print("Zero area:", (y == 0).sum(), "Train:", len(train), "Test:", len(test))

model = LinearRegressionScratch().fit(X_train, y_train)
pred = model.predict(X_test)
scores = [metrics(y_train, model.predict(X_train)), metrics(y_test, pred)]
results = pd.DataFrame(scores, index=["Train", "Test"],
                       columns=["MAE", "MSE", "RMSE", "R2"])
print(results.round(4))

i = y_test.argmax()
se = (y_test - pred)**2
print(f"Largest fire: {y_test[i]:.2f} ha, predicted: {pred[i]:.2f} ha, SSE share: {se[i] / se.sum():.2%}")
print("Negative predictions:", (pred < 0).sum())

fig, ax = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
for a, limit, bins in zip(ax[0], [1100, 20], [44, 20]):
    a.hist(y, bins=bins, range=(0, limit), color="teal", edgecolor="white")
    a.set(xlabel="Burned area (ha)", ylabel="Count", xlim=(0, limit))

ax[1, 0].scatter(y_test, pred, alpha=0.65)
ax[1, 0].plot([0, 45], [0, 45], "--", color="teal")
ax[1, 0].set(xlabel="Actual (ha, zoomed)", ylabel="Predicted (ha)", xlim=(-2, 45))
ax[1, 1].scatter(pred, y_test - pred, alpha=0.65)
ax[1, 1].axhline(0, ls="--", color="teal")
ax[1, 1].set(xlabel="Predicted (ha)", ylabel="Residual (ha)")
plt.show()
