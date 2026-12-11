"""Vectorised Black-Scholes with discrete dividends: prices, delta, gamma and implied volatility.

Dividends are escrowed: S* = S - PV(dividends before expiry), and the option is priced as one on a non-dividend
stock at S*. T is in years (calendar days / 365) and r is continuously compounded.

American exercise is ignored. For puts, the implied vol of an American price comes out slightly high when r > 0
(about 0.25 vol points for an at-the-money 30-day put at r = 5%, close to nothing at r = 0), so prefer near-the-money
contracts when it matters.

Everything broadcasts over numpy arrays and returns NaN where the inputs make no sense, rather than raising, so a
whole chain can be done in one call.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import ndtr

IV_LO = 1e-3
IV_HI = 5.0
IV_ITERATIONS = 60
DAYS_PER_YEAR = 365.0
FLAT_TOL = 1e-10      # a price this close to the minimum-vol price carries no vol information
_SQRT_2PI = np.sqrt(2.0 * np.pi)


def _is_call(cp) -> np.ndarray:
    """True for calls. Accepts 'call' / 'put' / 'C' / 'P' in any case; anything else raises."""
    arr = np.char.lower(np.asarray(cp, dtype=str))
    calls = (arr == 'call') | (arr == 'c')
    puts = (arr == 'put') | (arr == 'p')
    if not np.all(calls | puts):
        raise ValueError(f"cp must be 'call' or 'put', got {np.unique(arr[~(calls | puts)]).tolist()}")
    return calls


def _prep(S, K, T, r, sigma, cp, pv_div):
    S, K, T, r, sigma, pv_div = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, pv_div))
    is_call = _is_call(cp)
    S, K, T, r, sigma, pv_div, is_call = np.broadcast_arrays(S, K, T, r, sigma, pv_div, is_call)
    return S - pv_div, K, T, r, sigma, is_call


def _d1d2(S, K, T, r, sigma):
    valid = (T > 0) & (sigma > 0) & (S > 0) & (K > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(valid, T, 1.0)
        v = np.where(valid, sigma, 1.0)
        s = np.where(valid, S, 1.0)
        k = np.where(valid, K, 1.0)
        vol = v * np.sqrt(t)
        d1 = (np.log(s / k) + (r + 0.5 * v ** 2) * t) / vol
    return valid, s, k, t, vol, d1, d1 - vol


def _price(S, K, T, r, sigma, is_call):
    valid, s, k, t, _, d1, d2 = _d1d2(S, K, T, r, sigma)
    df = np.exp(-r * t)
    call = s * ndtr(d1) - k * df * ndtr(d2)
    put = k * df * ndtr(-d2) - s * ndtr(-d1)
    return np.where(valid, np.where(is_call, call, put), np.nan)


def bs_price(S, K, T, r, sigma, cp, pv_div=0.0):
    """European price. Returns an array (0-d for scalar inputs)."""
    return _price(*_prep(S, K, T, r, sigma, cp, pv_div))


def bs_delta(S, K, T, r, sigma, cp, pv_div=0.0):
    """dPrice/dS*: in [0, 1] for calls, [-1, 0] for puts."""
    S_, K_, T_, r_, v_, is_call = _prep(S, K, T, r, sigma, cp, pv_div)
    valid, *_, d1, _ = _d1d2(S_, K_, T_, r_, v_)
    return np.where(valid, np.where(is_call, ndtr(d1), ndtr(d1) - 1.0), np.nan)


def bs_gamma(S, K, T, r, sigma, cp='call', pv_div=0.0):
    """d2Price/dS*2, the same for calls and puts."""
    S_, K_, T_, r_, v_, _ = _prep(S, K, T, r, sigma, cp, pv_div)
    valid, s, _, _, vol, d1, _ = _d1d2(S_, K_, T_, r_, v_)
    return np.where(valid, np.exp(-0.5 * d1 ** 2) / _SQRT_2PI / (s * vol), np.nan)


def implied_vol(price, S, K, T, r, cp, pv_div=0.0):
    """Implied volatility by vectorised bisection on [IV_LO, IV_HI].

    NaN where the price is outside the prices those two vols give, within FLAT_TOL of the low one (no information),
    where T <= 0, or where any input is NaN. Bisection is slower than Newton per element but never diverges, and
    a whole chain still solves in one call.
    """
    price = np.asarray(price, dtype=float)
    S_, K_, T_, r_, _, is_call = _prep(S, K, T, r, 1.0, cp, pv_div)
    price, S_, K_, T_, r_, is_call = np.broadcast_arrays(price, S_, K_, T_, r_, is_call)
    lo = np.full(price.shape, IV_LO)
    hi = np.full(price.shape, IV_HI)
    p_lo = _price(S_, K_, T_, r_, lo, is_call)
    p_hi = _price(S_, K_, T_, r_, hi, is_call)
    with np.errstate(invalid='ignore'):
        ok = ((T_ > 0) & np.isfinite(price) & np.isfinite(p_lo) & np.isfinite(p_hi)
              & (price - p_lo > FLAT_TOL) & (price <= p_hi))
    for _ in range(IV_ITERATIONS):
        mid = 0.5 * (lo + hi)
        above = _price(S_, K_, T_, r_, mid, is_call) > price
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def year_fraction(d: date, expiry: date) -> float:
    """Calendar days from d to expiry / 365."""
    return (expiry - d).days / DAYS_PER_YEAR


def pv_dividends(as_of: date, expiry: date, r: float, dividends: Iterable[Tuple[date, float]]) -> float:
    """Present value at ``as_of`` of (ex_date, amount) pairs with ex_date in (as_of, expiry]."""
    total = 0.0
    for ex_date, amount in dividends:
        if ex_date is None or amount is None or not (as_of < ex_date <= expiry):
            continue
        total += float(amount) * float(np.exp(-float(r) * (ex_date - as_of).days / DAYS_PER_YEAR))
    return total


STALE_PERIODS = 1.5
STALE_DAYS_NO_FREQUENCY = 400
NON_REGULAR_DISTRIBUTIONS = frozenset({'special', 'supplemental', 'irregular', 'other'})


def _positive(x) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) and f > 0 else None


def expected_dividends(history: Iterable[Sequence], as_of: date, expiry: date, frequency: Optional[float] = None,
                       exclude_types: Iterable[str] = NON_REGULAR_DISTRIBUTIONS,
                       splits: Optional[Iterable[Sequence]] = None) -> List[Tuple[date, float]]:
    """A point-in-time dividend forecast for (as_of, expiry], as (ex_date, amount) pairs for pv_dividends.

    ``history`` rows are (ex_date, cash_amount, declaration_date, frequency[, distribution_type]), with frequency in
    payments per year. Nothing after ``as_of`` is read except ex-dates already declared by then:

    * amount: the last regular payment with ex_date <= as_of, scaled by split_from / split_to for each ``splits`` row
      (execution_date, split_from, split_to) executed after that payment and by ``as_of``. Many feeds publish each
      amount as declared, before later splits.
    * suspended payers (last paid more than 1.5 periods ago, or 400 days with no frequency) get nothing.
    * ex-dates: declared ones in the window, then projected forward from the latest known one every 365 / frequency
      days. Some ETFs declare a whole year of ex-dates in January while each amount is fixed only days before, which
      is why the amount never comes from a future row.
    """
    excluded = {str(t).lower() for t in exclude_types}
    regular = []
    for row in history:
        ex_date, amount, declared, freq = row[0], row[1], row[2], row[3]
        dist = row[4] if len(row) > 4 else None
        if ex_date is None or amount is None or not np.isfinite(float(amount)):
            continue
        if dist is not None and str(dist).lower() in excluded:
            continue
        regular.append((ex_date, float(amount), declared, freq))
    regular.sort(key=lambda r: (r[0], r[1]))
    paid = [r for r in regular if r[0] <= as_of]
    if not paid:
        return []
    last_ex, base, _, last_freq = paid[-1]
    for row in splits or ():
        executed, s_from, s_to = row[0], _positive(row[1]), _positive(row[2])
        if executed is not None and s_from and s_to and last_ex < executed <= as_of:
            base = base * s_from / s_to
    f = _positive(frequency) if frequency is not None else _positive(last_freq)
    max_age = STALE_PERIODS * DAYS_PER_YEAR / f if f is not None else STALE_DAYS_NO_FREQUENCY
    if (as_of - last_ex).days > max_age:
        return []
    known = sorted({r[0] for r in regular if as_of < r[0] <= expiry and r[2] is not None and r[2] <= as_of})
    out = [(ex, base) for ex in known]
    if f is not None:
        anchor = known[-1] if known else last_ex
        k = 1
        while True:
            nxt = anchor + timedelta(days=int(round(k * DAYS_PER_YEAR / f)))
            if nxt > expiry:
                break
            if nxt > as_of:
                out.append((nxt, base))
            k += 1
    return out
