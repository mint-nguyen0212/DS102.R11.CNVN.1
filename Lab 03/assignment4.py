from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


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

drop = ["month_aug", "day_sun"]
R_train, R_test = X_train.drop(columns=drop), X_test.drop(columns=drop)

model = LinearRegressionScratch().fit(R_train, y_train)
reg = LinearRegression().fit(R_train, y_train)
pred, pred_sk = model.predict(R_test), reg.predict(R_test)

scores = [metrics(y_test, pred), metrics(y_test, pred_sk)]
results = pd.DataFrame(scores, index=["NumPy", "Scikit-learn"],
                       columns=["MAE", "MSE", "RMSE", "R2"])
print(results.round(4))

for name, a, b in [("Intercept", model.beta[0], reg.intercept_),
                   ("Coefficients", model.beta[1:], reg.coef_),
                   ("Predictions", pred, pred_sk)]:
    print(f"{name}: max error = {np.max(abs(a - b)):.2e}, match = {np.allclose(a, b, atol=1e-9, rtol=0)}")
