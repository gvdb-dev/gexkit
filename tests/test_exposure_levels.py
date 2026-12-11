from datetime import date

import pytest

from gexkit import exposure as E
from gexkit import levels as L

D = date(2026, 12, 10)
EXP = date(2026, 12, 18)


def test_sign_convention():
    # 10 contracts, gamma 0.05, spot 100: |GEX| = 0.05 * 10 * 100 * 100^2 = 500,000
    assert E.gamma_exposure(0.05, 10, 100, 'call') == pytest.approx(500_000)
    assert E.gamma_exposure(0.05, 10, 100, 'put') == pytest.approx(-500_000)
    # Both legs are long delta for the dealer.
    assert E.delta_exposure(0.4, 10, 100, 'call') == pytest.approx(40_000)
    assert E.delta_exposure(-0.4, 10, 100, 'put') == pytest.approx(40_000)


def test_put_call_delta_imbalance():
    assert E.put_call_delta_imbalance(-300, 100) == (200, 0.75)
    assert E.put_call_delta_imbalance(0, 0) == (0, None)


def test_strike_profile_and_wall_score():
    rows = E.strike_profile([(EXP, 102, 'call', 10, 5, 0.05, 0.4), (EXP, 102, 'put', 4, 1, 0.05, -0.6)], 100, D)
    r = rows[0]
    assert (r['dte'], r['call_oi'], r['put_oi']) == (8, 10, 4)
    assert r['net_gex'] == pytest.approx(500_000 - 200_000)
    assert r['distance_pct'] == pytest.approx(2.0)
    assert r['call_wall_score'] == pytest.approx(500_000 / 2.0)


def _strike(k, net, call=None, put=None, spot=100.0):
    call = call if call is not None else max(net, 0)
    put = put if put is not None else min(net, 0)
    d = (k - spot) / spot * 100
    s = max(0.01, abs(d))
    return {'strike': float(k), 'call_gex': float(call), 'put_gex': float(put), 'net_gex': float(call + put),
            'call_dex': 1.0, 'put_dex': 1.0, 'net_dex': 2.0, 'distance_pct': d,
            'call_wall_score': abs(call) / s, 'put_wall_score': abs(put) / s, 'net_wall_score': abs(call + put) / s}


def test_gamma_flip_interpolates():
    # Net GEX -2M at 98, +2M at 102: the zero crossing is halfway, at 100.
    strikes = [_strike(96, -3e6), _strike(98, -2e6), _strike(102, 2e6), _strike(104, 3e6)]
    assert L.gamma_flip(strikes, 101.0) == 100.0
    f = L.net_gex_curve(strikes, 101.0)
    assert f(99.0) == pytest.approx(-1e6)


def test_gamma_flip_without_crossing():
    strikes = [_strike(98, 5e6), _strike(100, 1e6), _strike(102, 4e6)]
    assert L.gamma_flip(strikes, 100.0) == 100.0


def test_walls_never_atm_and_sided():
    # The score is |GEX| / distance %, so 10x the gamma at 5% away beats 1x at 1% away.
    spot = 100.0
    strikes = [_strike(100, 0, call=9e9, put=-9e9)]                      # huge ATM gamma
    strikes += [_strike(k, 0, call=1e6 * (10 if k == 105 else 1), put=0) for k in range(101, 111)]
    strikes += [_strike(k, 0, call=0, put=-1e6 * (10 if k == 95 else 1)) for k in range(90, 100)]
    walls = L.select_walls(strikes, spot)
    assert walls['call_walls'][0]['strike'] == 105.0
    assert walls['put_walls'][0]['strike'] == 95.0
    assert all(w['strike'] != 100.0 for side in walls.values() for w in side)


def test_min_distance():
    assert L.min_wall_distance_pct(2.0, 100.0) == pytest.approx(1.0)
    assert L.min_wall_distance_pct(None, 100.0) is None


def test_gamma_max_pain_hand_checked():
    # Calls only at 95 and puts only at 105, equal size: loss at S is 1e6*max(S-95,0) + 1e6*max(105-S,0) = 1e7 for
    # every S in [95, 105]; the first minimum in strike order wins.
    strikes = [_strike(95, 0, call=1e6, put=0), _strike(100, 0, call=0, put=0), _strike(105, 0, call=0, put=-1e6)]
    assert L.gamma_max_pain(strikes, 100.0) == 95.0
    # Triple the call gamma at 95: loss is 1e7 at 95, 2e7 at 100 and 3e7 at 105, so 95 is now the clear minimum.
    strikes[0]['call_gex'] = 3e6
    assert L.gamma_max_pain(strikes, 100.0) == 95.0
    # Move the weight to the puts instead: loss is 3e7 at 95, 2e7 at 100 and 1e7 at 105.
    strikes[0]['call_gex'], strikes[2]['put_gex'] = 1e6, -3e6
    assert L.gamma_max_pain(strikes, 100.0) == 105.0


def test_pin_zone():
    spot = 100.0
    strikes = [_strike(100, 0, call=8e6, put=-8e6), _strike(105, 0, call=1e5, put=-1e5)]
    pin = L.pin_zone(strikes, spot, L.INDEX)
    assert pin['pin_type'] == 'single' and pin['pin_strike'] == 100.0 and pin['pin_confidence'] == 'HIGH'
    assert L.pin_zone(strikes, 103.0, L.INDEX) is None           # too far from spot


def test_regime():
    assert L.classify_regime(105, 100, 2e6).regime == L.POSITIVE_GEX
    assert L.classify_regime(95, 100, -2e6).regime == L.NEGATIVE_GEX
    r = L.classify_regime(100.2, 100, 2e6)
    assert (r.regime, r.neutral_reason, r.stability) == (L.NEUTRAL, 'transition_with_pressure', 'FRAGILE')
    assert L.classify_regime(105, 100, 5e4).neutral_reason == 'low_magnitude'
    assert L.classify_regime(105, None, 2e6).regime == L.UNKNOWN
    assert L.classify_regime(105, 100, -2e6).confidence == 'LOW'


def test_profile_for():
    assert L.profile_for('spy') is L.INDEX
    assert L.profile_for('TSLA') is L.HIGH_BETA
    assert L.profile_for('KO') is L.STOCK
    assert L.profile_for('KO', index_symbols={'KO'}) is L.INDEX


def test_end_to_end_from_chain():
    spot = 100.0
    chain = []
    for k in range(80, 121, 2):
        # call gamma heavier above spot, put gamma heavier below: a flip near spot
        chain.append((EXP, k, 'call', 1000 if k >= 100 else 200, 0, 0.03, 0.5))
        chain.append((EXP, k, 'put', 1000 if k < 100 else 200, 0, 0.03, -0.5))
    rows = E.strike_profile(chain, spot, D)
    strikes = E.collapse_strikes(rows, expiries=[E.nearest_expiry(rows, 3)])
    out = L.gamma_levels(strikes, spot, symbol='KO')
    assert out['profile'] == 'stock'
    assert 98 <= out['gamma_flip'] <= 100
    assert out['call_walls'] and all(w['strike'] > spot for w in out['call_walls'])
    assert out['put_walls'] and all(w['strike'] < spot for w in out['put_walls'])
    # put OI: 10 strikes x 1000 + 11 x 200; call OI: 11 x 1000 + 10 x 200
    assert out['put_call_delta_ratio'] == pytest.approx(12200 / 25200)
