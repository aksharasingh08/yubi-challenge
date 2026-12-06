"""Term sheet, schedule generation and cash-flow preparation."""
from __future__ import annotations
import calendar
from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
from .daycount import DayCount, yearfrac


def add_months(d: date, n: int, eom: bool = False) -> date:
    m = d.year * 12 + (d.month - 1) + n
    y, mo = divmod(m, 12)
    mo += 1
    last = calendar.monthrange(y, mo)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(y, mo, last)
    return date(y, mo, min(d.day, last))


def adjust(d: date, bdc: str, holidays: frozenset = frozenset()) -> date:
    """Business-day adjustment of PAYMENT dates (weekends + optional holidays)."""
    if bdc == "none":
        return d
    def is_bd(x): return x.weekday() < 5 and x not in holidays
    r = d
    while not is_bd(r):
        r += timedelta(days=1)
    if bdc == "modified_following" and r.month != d.month:
        r = d
        while not is_bd(r):
            r -= timedelta(days=1)
    return r


@dataclass(frozen=True)
class Bond:
    issue: date
    maturity: date
    coupon: float                 # annual rate, e.g. 0.0575
    freq: int = 2                 # payments per year (must divide 12)
    daycount: DayCount = DayCount.THIRTY_360_US
    face: float = 100.0
    redemption: float = 100.0
    bdc: str = "none"             # none | following | modified_following
    eom: bool = True
    holidays: frozenset = frozenset()

    def __post_init__(self):
        if self.freq not in (1, 2, 3, 4, 6, 12):
            raise ValueError("freq must divide 12")
        if self.maturity <= self.issue:
            raise ValueError("maturity must be after issue")
        if self.coupon < 0:
            raise ValueError("coupon must be >= 0")


def _periods(conv: DayCount, a: date, b: date, ns: date, ne: date, f: int) -> float:
    """Length of [a,b] measured in coupon periods of the notional period [ns,ne]."""
    if conv is DayCount.ACT_ACT_ICMA:
        return (b - a).days / (ne - ns).days
    return yearfrac(conv, a, b) * f


@dataclass(frozen=True)
class Prepared:
    """Cash flows remaining after settlement: (time in coupon periods, amount)."""
    times: np.ndarray
    amounts: np.ndarray
    accrued: float
    freq: int
    pay_dates: tuple


def schedule(bond: Bond):
    """Backward-from-maturity notional dates; list of (ns, ne, eff_start, amount)."""
    step = 12 // bond.freq
    dates = [bond.maturity]
    k = 1
    while True:
        d = add_months(bond.maturity, -k * step, bond.eom)
        dates.append(d)
        if d <= bond.issue:
            break
        k += 1
    dates.reverse()
    out = []
    for ns, ne in zip(dates[:-1], dates[1:]):
        eff = max(ns, bond.issue)
        full = bond.face * bond.coupon / bond.freq
        if eff == ns:
            amt = full
        else:  # short first stub: pro-rata coupon
            amt = full * _periods(bond.daycount, eff, ne, ns, ne, bond.freq) / \
                _periods(bond.daycount, ns, ne, ns, ne, bond.freq)
        out.append((ns, ne, eff, amt))
    return out


def prepare(bond: Bond, settle: date) -> Prepared:
    if settle < bond.issue:
        raise ValueError("settlement before issue")
    if settle >= bond.maturity:
        raise ValueError("settlement on/after maturity: nothing to price")
    sched = schedule(bond)
    j = next(i for i, (_, ne, _, _) in enumerate(sched) if ne > settle)
    f = bond.freq
    ns, ne, eff, amt = sched[j]
    w = _periods(bond.daycount, settle, ne, ns, ne, f)
    accrued = amt * _periods(bond.daycount, eff, settle, ns, ne, f) / \
        _periods(bond.daycount, eff, ne, ns, ne, f)
    times, amts, pays = [], [], []
    for i in range(j, len(sched)):
        a = sched[i][3]
        if i == len(sched) - 1:
            a += bond.redemption
        times.append(w + (i - j))
        amts.append(a)
        pays.append(adjust(sched[i][1], bond.bdc, bond.holidays))
    return Prepared(np.array(times), np.array(amts), accrued, f, tuple(pays))
