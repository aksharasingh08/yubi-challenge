"""End-to-end demo: price sample bonds, write CSV, elasticity demo, benchmark."""
from __future__ import annotations
import csv, os, sys, time
from datetime import date, timedelta
import numpy as np
from . import (Bond, DayCount, prepare, yield_from_clean, metrics, BatchPricer,
               dirty_price, fit_constant_elasticity, yield_elasticity, arc_elasticity)

DATA = os.environ.get("BOND_DATA", "data/sample_bonds.csv")
OUT = os.environ.get("BOND_OUT", "output")


def d(s): return date.fromisoformat(s)


def price_file():
    rows = []
    with open(DATA) as fh:
        for r in csv.DictReader(fh):
            b = Bond(d(r["issue"]), d(r["maturity"]), float(r["coupon"]), int(r["freq"]),
                     DayCount(r["daycount"]))
            p = prepare(b, d(r["settle"]))
            y = yield_from_clean(p, float(r["clean_price"]))
            m = metrics(p, y)
            rows.append({"id": r["id"], "ytm_pct": round(y * 100, 6),
                         "accrued": round(m["accrued"], 6), "dirty": round(m["dirty"], 6),
                         "mod_dur": round(m["modified"], 4), "convexity": round(m["convexity"], 4),
                         "dv01": round(m["dv01"], 6),
                         "roundtrip_err": abs(dirty_price(p, y) - p.accrued - float(r["clean_price"]))})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{'id':<11}{'YTM%':>10}{'accrued':>10}{'dirty':>10}{'modDur':>8}{'convex':>9}{'DV01':>9}")
    for r in rows:
        print(f"{r['id']:<11}{r['ytm_pct']:>10.4f}{r['accrued']:>10.4f}{r['dirty']:>10.4f}"
              f"{r['mod_dur']:>8.3f}{r['convexity']:>9.2f}{r['dv01']:>9.4f}")
    return rows


def elasticity_demo():
    rng = np.random.default_rng(42)
    prices = np.linspace(94, 106, 25)
    qty = 1e6 * (prices / 100) ** -4.0 * np.exp(rng.normal(0, 0.02, prices.size))
    fit = fit_constant_elasticity(prices, qty)
    b = Bond(d("2020-06-30"), d("2030-06-30"), 0.045, 2, DayCount.ACT_ACT_ISDA)
    p = prepare(b, d("2025-03-14")); y = yield_from_clean(p, 98.2); m = metrics(p, y)
    ye = yield_elasticity(fit["elasticity"], m["modified"], y, m["dirty"], m["clean"])
    print(f"\nElasticity (synthetic demand, true eps=-4): fitted={fit['elasticity']:.3f} "
          f"R2={fit['r2']:.4f} | arc={arc_elasticity(prices[0], qty[0], prices[-1], qty[-1]):.3f} "
          f"| d lnQ/d ln(yield)={ye:.3f}")


def benchmark(n=20000):
    rng = np.random.default_rng(7)
    convs = list(DayCount)
    base = date(2025, 1, 1)
    t0 = time.perf_counter()
    prep = []
    for _ in range(n):
        issue = base - timedelta(days=int(rng.integers(0, 3000)))
        mat = base + timedelta(days=int(rng.integers(400, 9000)))
        b = Bond(issue, mat, float(rng.uniform(0, 0.12)), int(rng.choice([1, 2, 4, 12])),
                 convs[int(rng.integers(len(convs)))])
        prep.append(prepare(b, base))
    t_prep = time.perf_counter() - t0
    ys = rng.uniform(0.01, 0.15, n)
    bp = BatchPricer(prep)
    t0 = time.perf_counter(); clean = bp.clean(ys); t_vec = time.perf_counter() - t0
    t0 = time.perf_counter()
    scal = np.array([dirty_price(p, y) - p.accrued for p, y in zip(prep, ys)])
    t_scal = time.perf_counter() - t0
    t0 = time.perf_counter(); y_back = bp.ytm(clean); t_ytm = time.perf_counter() - t0
    ok = ~np.isnan(y_back)
    print(f"\nBenchmark n={n}: schedule+cashflow build {n/t_prep:,.0f} bonds/s | "
          f"scalar price {n/t_scal:,.0f}/s | vectorised price {n/t_vec:,.0f}/s "
          f"(x{t_scal/t_vec:.1f}) | vectorised YTM {n/t_ytm:,.0f}/s")
    print(f"max |vec-scalar| = {np.max(np.abs(clean-scal)):.2e} | "
          f"YTM round-trip max err = {np.max(np.abs(y_back[ok]-ys[ok])):.2e} | solved {ok.mean()*100:.2f}%")


def main():
    price_file(); elasticity_demo(); benchmark()


if __name__ == "__main__":
    sys.exit(main())
