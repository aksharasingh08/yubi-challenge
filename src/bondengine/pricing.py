"""Scalar pricing, yield solver, risk metrics, and a Decimal reference implementation."""
from __future__ import annotations
from decimal import Decimal, getcontext
import numpy as np
from .bond import Prepared

Y_LO_FACTOR = -0.99   # y > -0.99*freq keeps (1+y/f) > 0
Y_HI = 10.0


def dirty_price(p: Prepared, y: float) -> float:
    return float(np.sum(p.amounts * (1.0 + y / p.freq) ** (-p.times)))


def clean_price(p: Prepared, y: float) -> float:
    return dirty_price(p, y) - p.accrued


def _dirty_and_slope(p: Prepared, y: float):
    b = 1.0 + y / p.freq
    pv = p.amounts * b ** (-p.times)
    return float(pv.sum()), float(-(p.times * pv).sum() / (p.freq * b))


def yield_from_clean(p: Prepared, clean: float, tol: float = 1e-13, maxit: int = 200) -> float:
    """Safeguarded Newton: Newton step, falls back to bisection if it leaves the bracket."""
    target = clean + p.accrued
    if target <= 0:
        raise ValueError("price must be positive")
    lo, hi = Y_LO_FACTOR * p.freq, Y_HI
    with np.errstate(over="ignore"):
        out_of_range = dirty_price(p, lo) < target or dirty_price(p, hi) > target
    if out_of_range:
        raise ValueError("price outside solvable yield range")
    y = 0.05
    for _ in range(maxit):
        price, slope = _dirty_and_slope(p, y)
        err = price - target
        if err > 0:
            lo = y
        else:
            hi = y
        ynew = y - err / slope if slope != 0 else 0.5 * (lo + hi)
        if not (lo < ynew < hi):
            ynew = 0.5 * (lo + hi)
        if abs(ynew - y) < tol:
            return ynew
        y = ynew
    return y


def metrics(p: Prepared, y: float) -> dict:
    """Macaulay/modified duration, convexity (years^2), DV01 per 100 face."""
    f = p.freq
    b = 1.0 + y / f
    pv = p.amounts * b ** (-p.times)
    dirty = pv.sum()
    t = p.times / f
    mac = float((t * pv).sum() / dirty)
    mod = mac / b
    conv = float((p.amounts * p.times * (p.times + 1) * b ** (-p.times - 2)).sum() / (f * f * dirty))
    return {"dirty": float(dirty), "clean": float(dirty - p.accrued), "accrued": p.accrued,
            "macaulay": mac, "modified": mod, "convexity": conv,
            "dv01": mod * float(dirty) * 1e-4}


def dirty_price_decimal(p: Prepared, y: float) -> Decimal:
    """Arbitrary-precision reference proving float results agree to ~1e-10."""
    getcontext().prec = 50
    b = Decimal(1) + Decimal(repr(y)) / Decimal(p.freq)
    total = Decimal(0)
    for t, a in zip(p.times, p.amounts):
        total += Decimal(repr(float(a))) / (b ** Decimal(repr(float(t))))
    return total
