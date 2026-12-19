"""Multi-output ridge decoder + metrics. No sklearn dependency:
closed-form ridge on standardised features (train-only statistics)."""
import numpy as np


class RidgeDecoder:
    def __init__(self, alpha=100.0, channels=tuple(range(7))):
        self.alpha = float(alpha)
        self.channels = tuple(channels)

    def _cols(self):
        # features layout: [rms(7), mav(7), wl(7)]
        return [b * 7 + c for b in range(3) for c in self.channels]

    def fit(self, X, Y):
        Xc = X[:, self._cols()]
        self.mu_ = Xc.mean(0)
        self.sd_ = Xc.std(0)
        self.sd_[self.sd_ < 1e-9] = 1.0
        Z = (Xc - self.mu_) / self.sd_
        self.y_mu_ = Y.mean(0)
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.W_ = np.linalg.solve(A, Z.T @ (Y - self.y_mu_))
        return self

    def predict(self, X):
        Z = (X[:, self._cols()] - self.mu_) / self.sd_
        return Z @ self.W_ + self.y_mu_


def joint_metrics(y_true, y_pred):
    """Per-joint MAE / RMSE / R2 (negative R2 retained)."""
    err = y_pred - y_true
    mae = np.abs(err).mean(0)
    rmse = np.sqrt((err ** 2).mean(0))
    ss_res = (err ** 2).sum(0)
    ss_tot = ((y_true - y_true.mean(0)) ** 2).sum(0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    return mae, rmse, r2
