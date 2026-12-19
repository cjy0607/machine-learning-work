"""Focal-loss logistic regression (numpy/scipy, no deep-learning dependency)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _sigmoid(z):
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


class FocalLogisticRegression:
    """Binary logistic regression trained with focal loss.

    L = -alpha_t (1 - p_t)^gamma log(p_t) + 0.5 * l2 * ||w||^2
    where p_t = p for y=1 and 1-p for y=0.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 l2: float = 1e-4, max_iter: int = 300):
        self.alpha = alpha
        self.gamma = gamma
        self.l2 = l2
        self.max_iter = max_iter
        self.coef_ = None
        self.intercept_ = 0.0
        self.optimizer_result_ = None

    def _objective(self, theta, X, y):
        w = theta[:-1]
        b = theta[-1]
        z = X @ w + b
        p = _sigmoid(z)
        q = np.where(y == 1, p, 1.0 - p)
        q = np.clip(q, 1e-12, 1.0 - 1e-12)
        alpha_t = np.where(y == 1, self.alpha, 1.0 - self.alpha)
        loss = -alpha_t * (1.0 - q) ** self.gamma * np.log(q)
        loss = loss.mean() + 0.5 * self.l2 * float(w @ w)

        # dL/dz = s * alpha_t * [gamma*q*(1-q)^gamma*log(q) - (1-q)^(gamma+1)]
        s = 2.0 * y - 1.0
        gz = s * alpha_t * (
            self.gamma * q * (1.0 - q) ** self.gamma * np.log(q)
            - (1.0 - q) ** (self.gamma + 1.0)
        )
        gw = (X.T @ gz) / len(y) + self.l2 * w
        gb = float(gz.mean())
        return float(loss), np.concatenate([gw, [gb]])

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        theta0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
        res = minimize(
            self._objective, theta0, args=(X, y), jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-6},
        )
        self.optimizer_result_ = res
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p, p])


def gradient_check(seed: int = 0) -> float:
    """Finite-difference check of the analytic gradient; returns max abs error."""
    rng = np.random.RandomState(seed)
    X = rng.randn(20, 4)
    y = (rng.rand(20) < 0.3).astype(float)
    obj = FocalLogisticRegression(alpha=0.25, gamma=2.0, l2=1e-3)
    theta = rng.randn(5)
    _, grad = obj._objective(theta, X, y)
    eps = 1e-6
    numeric = np.zeros_like(theta)
    for i in range(len(theta)):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        fp, _ = obj._objective(tp, X, y)
        fm, _ = obj._objective(tm, X, y)
        numeric[i] = (fp - fm) / (2 * eps)
    return float(np.max(np.abs(grad - numeric)))
