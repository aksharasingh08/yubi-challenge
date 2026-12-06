from datetime import date
import numpy as np
import pytest
from bondengine import (Bond, DayCount, prepare, dirty_price, clean_price, yield_from_clean,
                        metrics, BatchPricer, dirty_price_decimal, yearfrac,
                        fit_constant_elasticity, arc_elasticity)
from bondengine.bond import add_months, adjust
from bondengine.daycount import days_30_360_us, days_30e_360

D = date


# ---------- day counts ----------
def test_30_360_us_month_end():
    assert days_30_360_us(D(2024, 1, 31), D(2024, 3, 31)) == 60
    assert days_30_360_us(D(2024, 2, 29), D(2024, 3, 31)) == 30   # last-Feb -> 30
    assert days_30e_360(D(2024, 1, 31), D(2024, 3, 31)) == 60


def test_act_act_isda_leap_year():
    assert yearfrac(DayCount.ACT_ACT_ISDA, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(1.0)
    assert yearfrac(DayCount.ACT_ACT_ISDA, D(2023, 7, 1), D(2024, 7, 1)) == \
        pytest.approx(184 / 365 + 182 / 366)
    assert yearfrac(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(366 / 365)


def test_add_months_eom():
    assert add_months(D(2025, 2, 28), 6, eom=True) == D(2025, 8, 31)
    assert add_months(D(2025, 2, 28), 6, eom=False) == D(2025, 8, 28)
    assert add_months(D(2024, 8, 31), -6, eom=True) == D(2024, 2, 29)


def test_business_day_adjust():
    sat = D(2025, 3, 15)
    assert adjust(sat, "following") == D(2025, 3, 17)
    assert adjust(D(2025, 8, 30), "modified_following") == D(2025, 8, 29)
    assert adjust(sat, "none") == sat


# ---------- golden values ----------
def test_excel_price_parity():
    # Excel: PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
    b = Bond(D(2007, 11, 15), D(2017, 11, 15), 0.0575, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2008, 2, 15))
    assert clean_price(p, 0.065) == pytest.approx(94.63436162, abs=1e-7)
    assert p.accrued == pytest.approx(1.4375)   # 90/180 of 2.875
    assert yield_from_clean(p, 94.63436162) == pytest.approx(0.065, abs=1e-9)


def test_par_bond_prices_at_par():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.05, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2020, 1, 15))
    assert clean_price(p, 0.05) == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_closed_form():
    b = Bond(D(2025, 1, 15), D(2030, 1, 15), 0.0, 1, DayCount.THIRTY_360_US)
    p = prepare(b, D(2025, 1, 15))
    assert clean_price(p, 0.04) == pytest.approx(100 / 1.04 ** 5, abs=1e-10)


def test_accrued_mid_period():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.06, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2025, 3, 15))      # 2 months into period
    assert p.accrued == pytest.approx(3.0 * 60 / 180)


def test_stub_first_coupon_prorated():
    b = Bond(D(2025, 1, 10), D(2030, 3, 15), 0.06, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2025, 1, 10))
    assert p.amounts[0] == pytest.approx(3.0 * 65 / 180)   # 30/360 Jan10->Mar15 = 65 days


# ---------- invariants ----------
def _random_bond(rng):
    issue = D(2015, 1, 1).replace(month=int(rng.integers(1, 13)), day=int(rng.integers(1, 29)))
    mat = D(issue.year + int(rng.integers(2, 25)), int(rng.integers(1, 13)), int(rng.integers(1, 29)))
    conv = list(DayCount)[int(rng.integers(6))]
    return Bond(issue, mat, float(rng.uniform(0, 0.12)), int(rng.choice([1, 2, 4, 12])), conv)


def test_price_monotone_decreasing_in_yield():
    rng = np.random.default_rng(1)
    for _ in range(200):
        b = _random_bond(rng)
        p = prepare(b, b.issue)
        ys = np.linspace(-0.02, 0.4, 40)
        prices = [dirty_price(p, y) for y in ys]
        assert all(a > c for a, c in zip(prices, prices[1:]))


def test_price_yield_roundtrip_all_conventions():
    rng = np.random.default_rng(2)
    for _ in range(300):
        b = _random_bond(rng)
        settle = b.issue + (b.maturity - b.issue) * float(rng.uniform(0, 0.9))
        p = prepare(b, settle)
        y = float(rng.uniform(-0.01, 0.3))
        assert yield_from_clean(p, clean_price(p, y)) == pytest.approx(y, abs=1e-9)


def test_convexity_positive_and_duration_matches_finite_difference():
    b = Bond(D(2020, 6, 30), D(2035, 6, 30), 0.045, 2, DayCount.ACT_ACT_ISDA)
    p = prepare(b, D(2025, 3, 14)); y = 0.05; h = 1e-6
    m = metrics(p, y)
    d_fd = -(dirty_price(p, y + h) - dirty_price(p, y - h)) / (2 * h) / m["dirty"]
    c_fd = (dirty_price(p, y + h) - 2 * dirty_price(p, y) + dirty_price(p, y - h)) / h ** 2 / m["dirty"]
    assert m["modified"] == pytest.approx(d_fd, rel=1e-6)
    assert m["convexity"] == pytest.approx(c_fd, rel=1e-4)
    assert m["convexity"] > 0 and m["macaulay"] > m["modified"]


def test_pull_to_par():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.05, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2030, 1, 14))
    for y in (0.01, 0.05, 0.2):
        assert clean_price(p, y) == pytest.approx(100.0, abs=0.05)


def test_decimal_parity():
    b = Bond(D(2020, 6, 30), D(2035, 6, 30), 0.045, 4, DayCount.ACT_ACT_ISDA)
    p = prepare(b, D(2025, 3, 14))
    assert float(dirty_price_decimal(p, 0.0537)) == pytest.approx(dirty_price(p, 0.0537), abs=1e-10)


def test_determinism():
    b = Bond(D(2020, 6, 30), D(2035, 6, 30), 0.045, 2, DayCount.ACT_365F)
    r = [dirty_price(prepare(b, D(2025, 3, 14)), 0.05) for _ in range(5)]
    assert len(set(r)) == 1


def test_batch_equals_scalar():
    rng = np.random.default_rng(3)
    prep, ys = [], []
    for _ in range(300):
        b = _random_bond(rng)
        prep.append(prepare(b, b.issue)); ys.append(float(rng.uniform(0.0, 0.2)))
    bp = BatchPricer(prep); ys = np.array(ys)
    scalar = np.array([clean_price(p, y) for p, y in zip(prep, ys)])
    assert np.max(np.abs(bp.clean(ys) - scalar)) < 1e-9
    assert np.nanmax(np.abs(bp.ytm(bp.clean(ys)) - ys)) < 1e-8


# ---------- edge cases / validation ----------
def test_settlement_on_coupon_date_excludes_that_coupon():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.05, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2025, 7, 15))
    assert p.accrued == 0.0 and p.times[0] == pytest.approx(1.0)


def test_negative_yield_and_extremes():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.01, 2, DayCount.THIRTY_360_US)
    p = prepare(b, D(2020, 1, 15))
    assert clean_price(p, -0.01) > 100
    assert yield_from_clean(p, clean_price(p, -0.01)) == pytest.approx(-0.01, abs=1e-9)


def test_invalid_inputs():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.05)
    with pytest.raises(ValueError): prepare(b, D(2030, 1, 15))
    with pytest.raises(ValueError): prepare(b, D(2019, 1, 1))
    with pytest.raises(ValueError): Bond(D(2030, 1, 1), D(2020, 1, 1), 0.05)
    with pytest.raises(ValueError): Bond(D(2020, 1, 1), D(2030, 1, 1), 0.05, freq=5)
    with pytest.raises(ValueError): yield_from_clean(prepare(b, D(2020, 1, 15)), -5.0)
    with pytest.raises(ValueError): yield_from_clean(prepare(b, D(2020, 1, 15)), 1e-9)


def test_batch_unsolvable_returns_nan():
    b = Bond(D(2020, 1, 15), D(2030, 1, 15), 0.05)
    bp = BatchPricer([prepare(b, D(2020, 1, 15))])
    assert np.isnan(bp.ytm(np.array([-10.0]))[0])


# ---------- elasticity ----------
def test_elasticity_recovers_true_value():
    p = np.linspace(90, 110, 30); q = 5e5 * (p / 100) ** -3.5
    fit = fit_constant_elasticity(p, q)
    assert fit["elasticity"] == pytest.approx(-3.5, abs=1e-9) and fit["r2"] > 0.999999
    assert arc_elasticity(100, 100, 101, 96) < 0
    with pytest.raises(ValueError): fit_constant_elasticity([100, 100], [1, 2])
