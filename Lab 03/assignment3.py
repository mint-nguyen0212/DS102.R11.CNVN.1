from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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


def vif(X):
    A = X.to_numpy()
    values = []
    for j, x in enumerate(A.T):
        B = design(np.delete(A, j, axis=1))
        e = x - B @ np.linalg.lstsq(B, x, rcond=None)[0]
        values.append(np.inf if np.allclose(e, 0) else np.var(x) / np.mean(e**2))
    return pd.Series(values, index=X.columns)


df = pd.read_csv(Path(__file__).with_name("forestfires.csv"))
idx = np.random.RandomState(42).permutation(len(df))
n = int(0.8 * len(df))
train, test = idx[-n:], idx[:-n]
X, y = df.drop(columns="area"), df.area.to_numpy()
X_train = pd.get_dummies(X.iloc[train], dtype=float)
X_test = pd.get_dummies(X.iloc[test], dtype=float).reindex(columns=X_train.columns, fill_value=0)
y_train, y_test = y[train], y[test]

drop = ["month_aug", "day_sun"]
R_train, R_test = X_train.drop(columns=drop), X_test.drop(columns=drop)

for name, X in [("Original", X_train), ("Reduced", R_train)]:
    A = design(X)
    print(f"{name}: {X.shape[1]} features, rank = {np.linalg.matrix_rank(A)}/{A.shape[1]}")

vifs = pd.DataFrame({"Original": vif(X_train), "Reduced": vif(R_train)})
print(vifs.round(2))

raw = LinearRegressionScratch().fit(X_train, y_train)
reduced = LinearRegressionScratch().fit(R_train, y_train)
pred, pred_red = raw.predict(X_test), reduced.predict(R_test)
scores = [metrics(y_test, pred), metrics(y_test, pred_red)]
results = pd.DataFrame(scores, index=["Original", "Reduced"],
                       columns=["MAE", "MSE", "RMSE", "R2"])
print(results.round(4))
print("Max prediction difference:", np.max(abs(pred - pred_red)))

fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
for ax, X, title in zip(axes, [X_train, R_train], ["Original", "Reduced"]):
    sns.heatmap(X.corr(), ax=ax, cmap="vlag", vmin=-1, vmax=1, square=True,
                xticklabels=1, yticklabels=1, cbar=False)
    ax.tick_params(labelsize=8)
    ax.set_title(title)
fig.colorbar(axes[0].collections[0], ax=axes, shrink=0.7)
plt.show()
