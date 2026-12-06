"""Vectorised pricing / yield solving for many bonds at once (NumPy, padded matrices)."""
from __future__ import annotations
from typing import Sequence
import numpy as np
from .bond import Prepared


class BatchPricer:
    def __init__(self, prepared: Sequence[Prepared]):
        n = len(prepared)
        m = max(len(p.times) for p in prepared)
        self.T = np.zeros((n, m))
        self.A = np.zeros((n, m))          # zero amounts in padding => no effect
        for i, p in enumerate(prepared):
            k = len(p.times)
            self.T[i, :k] = p.times
            self.A[i, :k] = p.amounts
        self.f = np.array([p.freq for p in prepared], dtype=float)
        self.accrued = np.array([p.accrued for p in prepared])

    def dirty(self, y) -> np.ndarray:
        b = 1.0 + np.asarray(y)[:, None] / self.f[:, None]
        return (self.A * b ** (-self.T)).sum(axis=1)

    def clean(self, y) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def ytm(self, clean, maxit: int = 100, tol: float = 1e-13) -> np.ndarray:
        """Vectorised safeguarded Newton. Unsolvable rows -> NaN."""
        target = np.asarray(clean) + self.accrued
        n = len(target)
        lo = -0.99 * self.f
        hi = np.full(n, 10.0)
        y = np.full(n, 0.05)
        for _ in range(maxit):
            b = 1.0 + y[:, None] / self.f[:, None]
            pv = self.A * b ** (-self.T)
            err = pv.sum(axis=1) - target
            slope = -(self.T * pv).sum(axis=1) / (self.f * b[:, 0])
            lo = np.where(err > 0, y, lo)
            hi = np.where(err <= 0, y, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                ynew = y - err / slope
            bad = ~((ynew > lo) & (ynew < hi))
            ynew = np.where(bad, 0.5 * (lo + hi), ynew)
            done = np.max(np.abs(ynew - y)) < tol
            y = ynew
            if done:
                break
        resid = np.abs(self.dirty(y) - target)
        return np.where((resid < 1e-7) & (target > 0), y, np.nan)
