# Yubi Challenge – Problem 1: High-Precision Bond Pricing Engine

Deterministic bond pricer: day-count conventions, schedule generation (EOM, stubs, business-day
adjustment), clean/dirty/accrued, safeguarded-Newton YTM, duration/convexity/DV01, price
elasticity of demand, and NumPy batch pricing.

## Run (one command, < 1 min)
    make run          # Docker: builds, runs the 21 tests, prices sample data, benchmarks
    make local        # no Docker: pip install + run
    make test         # pytest only

## Flow
`data/sample_bonds.csv` -> `Bond` (term sheet) -> `prepare()` (schedule + remaining cash flows,
accrued) -> `yield_from_clean()` / `BatchPricer` -> `metrics()` -> `output/results.csv`.

## Layout
- `src/bondengine/daycount.py` 30/360 US, 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA
- `src/bondengine/bond.py` term sheet, schedule, accrued, cash flows (ACT/ACT ICMA included)
- `src/bondengine/pricing.py` pricing, YTM solver, risk metrics, Decimal reference
- `src/bondengine/batch.py` vectorised pricing/YTM
- `src/bondengine/elasticity.py` price elasticity of demand
- `tests/` 21 unit / edge-case / invariant tests
