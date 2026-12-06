"""Day-count conventions. Pure functions on datetime.date -> deterministic."""
from __future__ import annotations
import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360_US = "30/360"        # Bond basis (Excel basis 0)
    THIRTY_E_360 = "30E/360"        # Eurobond basis (Excel basis 4)
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365"
    ACT_ACT_ISDA = "ACT/ACT"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"   # needs coupon-period context (see bond.py)


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def days_30_360_us(d1: date, d2: date) -> int:
    dd1, dd2 = d1.day, d2.day
    if _is_last_feb(d1) and _is_last_feb(d2):
        dd2 = 30
    if _is_last_feb(d1):
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def days_30e_360(d1: date, d2: date) -> int:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    if d2 < d1:
        return -_act_act_isda(d2, d1)
    if d1.year == d2.year:
        return (d2 - d1).days / (366 if calendar.isleap(d1.year) else 365)
    total = (date(d1.year + 1, 1, 1) - d1).days / (366 if calendar.isleap(d1.year) else 365)
    total += (d2.year - d1.year - 1)
    total += (d2 - date(d2.year, 1, 1)).days / (366 if calendar.isleap(d2.year) else 365)
    return total


def yearfrac(conv: DayCount, d1: date, d2: date) -> float:
    """Year fraction between d1 and d2 (ICMA falls back to ISDA outside a coupon context)."""
    if conv is DayCount.THIRTY_360_US:
        return days_30_360_us(d1, d2) / 360.0
    if conv is DayCount.THIRTY_E_360:
        return days_30e_360(d1, d2) / 360.0
    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    return _act_act_isda(d1, d2)
