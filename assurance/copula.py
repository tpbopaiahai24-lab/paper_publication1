"""Class-conditional Gaussian-copula population fitted to a dataset (known truth for Study 2)."""
import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf


class CopulaPopulation:
    def __init__(self, X, y):
        X = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        self.discrete = np.array([len(np.unique(c)) <= 12 for c in X.T])
        self.prev, self.cls = float(y.mean()), {}
        for c in (0, 1):
            Z = X[y == c]; n = len(Z)
            U = np.column_stack([(stats.rankdata(v) - 0.5) / n for v in Z.T])
            cov = LedoitWolf().fit(stats.norm.ppf(U)).covariance_
            sd = np.sqrt(np.diag(cov)); sd[sd == 0] = 1
            R = cov / np.outer(sd, sd); np.fill_diagonal(R, 1.0)
            self.cls[c] = (np.sort(Z, axis=0), np.linalg.cholesky(R + 1e-8 * np.eye(len(R))))

    def draw(self, n, c, rng):
        S, L = self.cls[c]; m = len(S)
        U = stats.norm.cdf(rng.standard_normal((n, S.shape[1])) @ L.T)
        out = np.empty_like(U); grid = (np.arange(m) + 0.5) / m
        for j in range(S.shape[1]):
            out[:, j] = (S[np.minimum((U[:, j] * m).astype(int), m - 1), j] if self.discrete[j]
                         else np.interp(U[:, j], grid, S[:, j]))
        return out

    def sample(self, n_pos, rng):
        n_neg = int(round(n_pos * (1 - self.prev) / self.prev))
        return np.vstack([self.draw(n_pos, 1, rng), self.draw(n_neg, 0, rng)]), np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
