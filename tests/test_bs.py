from datetime import date

import numpy as np
import pytest

from gexkit import bs


def test_textbook_call():
    # Hull's classic: S=K=100, T=1, r=5%, sigma=20% -> 10.4506
    assert float(bs.bs_price(100, 100, 1, 0.05, 0.2, 'call')) == pytest.approx(10.4506, abs=1e-4)


def test_put_call_parity():
    S, K, T, r, sig = 120.0, 110.0, 0.5, 0.03, 0.35
    c = float(bs.bs_price(S, K, T, r, sig, 'call'))
    p = float(bs.bs_price(S, K, T, r, sig, 'put'))
    assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-10)


def test_implied_vol_round_trip_on_a_chain():
    K = np.linspace(60, 140, 41)
    cp = np.where(K >= 100, 'call', 'put')
    sig = 0.15 + 0.002 * np.abs(K - 100)
    px = bs.bs_price(100, K, 0.25, 0.04, sig, cp, pv_div=0.8)
    assert np.allclose(bs.implied_vol(px, 100, K, 0.25, 0.04, cp, pv_div=0.8), sig, atol=1e-8)


def test_implied_vol_nan_where_undefined():
    out = bs.implied_vol([0.0, 90.0, 1.0], 100, 100, [0.25, 0.25, 0.0], 0.0, 'call')
    assert np.isnan(out).all()          # below intrinsic, above the max-vol price, expired


def test_greeks_match_finite_differences():
    S, K, T, r, sig, h = 100.0, 95.0, 0.3, 0.02, 0.4, 1e-3
    for cp in ('call', 'put'):
        up, dn = (float(bs.bs_price(S + d, K, T, r, sig, cp)) for d in (h, -h))
        mid = float(bs.bs_price(S, K, T, r, sig, cp))
        assert float(bs.bs_delta(S, K, T, r, sig, cp)) == pytest.approx((up - dn) / (2 * h), abs=1e-6)
        assert float(bs.bs_gamma(S, K, T, r, sig, cp)) == pytest.approx((up - 2 * mid + dn) / h ** 2, abs=1e-4)


def test_cp_spellings():
    assert float(bs.bs_price(100, 100, 1, 0, 0.2, 'C')) == float(bs.bs_price(100, 100, 1, 0, 0.2, 'call'))
    with pytest.raises(ValueError):
        bs.bs_price(100, 100, 1, 0, 0.2, 'straddle')


def test_expected_dividends_point_in_time():
    # Quarterly payer. Ex-dates for the year were declared in January, but the June amount was only paid in June:
    # as of April 1 the forecast must use the March amount for every future ex-date.
    hist = [
        (date(2026, 3, 20), 0.50, date(2026, 1, 5), 4),
        (date(2026, 6, 19), 0.55, date(2026, 1, 5), 4),
        (date(2026, 9, 18), 0.55, date(2026, 1, 5), 4),
    ]
    out = bs.expected_dividends(hist, date(2026, 4, 1), date(2026, 12, 31))
    assert out[:2] == [(date(2026, 6, 19), 0.50), (date(2026, 9, 18), 0.50)]
    assert all(a == 0.50 for _, a in out)


def test_expected_dividends_split_and_suspension():
    hist = [(date(2026, 1, 10), 1.00, date(2025, 12, 1), 4)]
    split = [(date(2026, 2, 1), 1, 4)]           # 4-for-1
    out = bs.expected_dividends(hist, date(2026, 3, 1), date(2026, 6, 30), splits=split)
    assert out and out[0][1] == pytest.approx(0.25)
    assert bs.expected_dividends(hist, date(2027, 1, 1), date(2027, 6, 30)) == []


def test_pv_dividends():
    pv = bs.pv_dividends(date(2026, 1, 1), date(2026, 12, 31), 0.0, [(date(2026, 3, 1), 1.0), (date(2027, 1, 5), 9.0)])
    assert pv == 1.0
