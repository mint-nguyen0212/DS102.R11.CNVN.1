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

A, B = X_train.to_numpy(), X_test.to_numpy()
mu, sigma = A.mean(0), A.std(0)
sigma[sigma == 0] = 1
Z_train, Z_test = (A - mu) / sigma, (B - mu) / sigma
print("Mean = 0:", np.allclose(Z_train.mean(0), 0))
print("Variance = 1:", np.allclose(Z_train.var(0), 1))

raw = LinearRegressionScratch().fit(A, y_train)
std = LinearRegressionScratch().fit(Z_train, y_train)
pred, pred_std = raw.predict(B), std.predict(Z_test)
scores = [metrics(y_test, pred), metrics(y_test, pred_std)]
results = pd.DataFrame(scores, index=["Original", "Standardized"],
                       columns=["MAE", "MSE", "RMSE", "R2"])
print(results.round(4))
print("Max prediction difference:", np.max(abs(pred - pred_std)))

coef = pd.DataFrame({"Original": raw.beta, "Standardized": std.beta},
                    index=["Intercept", *X_train.columns])
print(coef.loc[["Intercept", "X", "DMC", "temp", "wind"]].round(4))

keep = ~X_train.columns.isin(["month_aug", "day_sun"])
print("Condition number after removing redundant columns")
print("Original:", np.linalg.cond(design(A[:, keep])).round(2))
print("Standardized:", np.linalg.cond(design(Z_train[:, keep])).round(2))

plt.scatter(pred, pred_std, alpha=0.6)
plt.plot([pred.min(), pred.max()], [pred.min(), pred.max()], "--", color="teal")
plt.xlabel("Original predictions (ha)")
plt.ylabel("Standardized predictions (ha)")
plt.tight_layout()
plt.show()
