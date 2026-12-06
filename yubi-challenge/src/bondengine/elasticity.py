"""Price elasticity of demand.

Assumption (stated in SUBMISSION.md): demand follows a constant-elasticity curve
Q = Q0 * P^eps (eps < 0 for normal demand), estimated by log-log OLS from observed
(clean price, quantity) pairs, then translated to yield sensitivity via duration.
"""
from __future__ import annotations
import numpy as np


def fit_constant_elasticity(prices, quantities) -> dict:
    p, q = np.log(np.asarray(prices, float)), np.log(np.asarray(quantities, float))
    if len(p) < 2 or np.ptp(p) == 0:
        raise ValueError("need >=2 distinct prices")
    X = np.column_stack([np.ones_like(p), p])
    (a, eps), *_ = np.linalg.lstsq(X, q, rcond=None)
    resid = q - X @ np.array([a, eps])
    r2 = 1.0 - resid.var() / q.var() if q.var() > 0 else 1.0
    return {"elasticity": float(eps), "q0": float(np.exp(a)), "r2": float(r2)}


def arc_elasticity(p1, q1, p2, q2) -> float:
    """Midpoint (arc) elasticity: symmetric in direction of the price change."""
    dq = (q2 - q1) / ((q1 + q2) / 2)
    dp = (p2 - p1) / ((p1 + p2) / 2)
    return dq / dp


def yield_elasticity(price_elasticity: float, modified_duration: float, y: float,
                     dirty: float, clean: float) -> float:
    """d ln Q / d ln y = eps * (d ln P / dy) * y, using dP/dy ~= -ModDur * dirty."""
    return price_elasticity * (-modified_duration * dirty / clean) * y
