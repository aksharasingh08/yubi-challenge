# Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** [Akshara Singh]
**Institution & Roll Identifier:** [VIT Bhopal | 23BAI10392]
**GitHub Repository Link:** [https://github.com/aksharasingh08/yubi-challenge]
**Target Commit Hash:** [b11df57b0e9b2f4d79efb09152572e16fe8740b5]

## 1. Problem Definition
Price fixed-rate bonds deterministically from term-sheet conventions (day count, frequency,
end-of-month, stubs, business-day rules), return clean/dirty/accrued, invert price to yield,
report risk (duration, convexity, DV01), model price elasticity of demand, and do all of it at
high throughput.

## 2. Solution Approach with Use Case
1. User supplies a CSV of bonds (term sheet + settlement date + quoted clean price) or builds a `Bond`.
2. Engine generates the schedule and remaining cash flows, then accrued interest.
3. It solves yield from the clean price and outputs risk metrics to `output/results.csv`.
4. For portfolios, `BatchPricer` prices/solves thousands of bonds in one NumPy call.
5. Elasticity: fit demand vs. price, convert to sensitivity to yield via duration.

Trade-offs: float64 + NumPy for speed, with a 50-digit `Decimal` reference to prove accuracy
(vs. Decimal everywhere: ~50x slower). Schedule is built backward from maturity (market standard).

## 3. User Interface
CLI table + CSV output; Python API (`prepare`, `clean_price`, `yield_from_clean`, `metrics`).

## 4. System Architecture & Technical Approach
Street-convention price with fractional first period w:
`Dirty = sum_i CF_i / (1+y/f)^(w+i)`, `Clean = Dirty - Accrued`,
`Accrued = Coupon_cur * elapsed/period`. Coupon periods are the unit of time, so every
convention reduces to one `_periods()` function (ICMA uses actual-day ratios).
Yield solver: Newton with a maintained bisection bracket (price is strictly decreasing in y, so
the bracket always holds the root; guaranteed convergence). Macaulay duration, modified duration
`D/(1+y/f)`, convexity and DV01 are closed-form.
Elasticity: constant-elasticity demand `Q = Q0 P^eps`, estimated by log-log OLS; yield
elasticity `eps * (-ModDur * Dirty/Clean) * y`. **Assumption:** the brief's "price elasticity of
demand" is undefined, so this model is stated explicitly.
Data structures: frozen dataclasses (immutable term sheets), NumPy arrays of cash flows, padded
matrices for batch (zero-amount padding is neutral).

## 5. Invariants, Concurrency & Edge Conditions
Invariants (tested): price strictly decreasing in yield (200 random bonds); price->yield->price
round trip < 1e-9 across all conventions (300 random bonds); par bond prices at par; zero-coupon
closed form; pull-to-par; duration/convexity match finite differences; float vs. Decimal parity
< 1e-10; vectorised == scalar < 1e-9; determinism (no randomness, pure functions, no shared state
so thread-safe); Excel `PRICE` parity (94.63436162).
Edge cases: leap years, last-day-of-Feb 30/360, EOM rolling, settlement on coupon date, stub first
coupon, negative yields, unsolvable prices, invalid dates/frequencies, weekend payment dates.

## 6. Empirical Benchmarks
Env: [CPU / RAM / Python 3.11 / numpy 1.26.4]. 20,000 random bonds, seeded (seed 7), all 6
conventions, freq 1/2/4/12. Results: [PASTE benchmark output from `make run`].

## 7. Trade-Off Analysis & Scalability Limits
Bottleneck at 10x: schedule generation is pure Python (~4k bonds/s) and dominates; the padded
matrix wastes memory for mixed maturities. Remediation: cache schedules by (issue, maturity,
freq, convention), group bonds by length, multiprocess or Numba/Rust core, and shard by bond.
Limits: only short first stubs, fixed-rate bullets, weekend/holiday-list calendars.

## 8. AI Assistance Audit Log
Tools: [Claude]. Flaw found: [ first draft of my Excel
parity test asserted accrued = 0 when settlement was mid-period; diagnosed by recomputing
90/180 x 2.875 = 1.4375; fixed the test. Also a pull-to-par test used a tolerance too tight for
a 15-day gap; moved settlement to 1 day before maturity.]
