"""Dealer gamma (GEX) and delta (DEX) exposure, per contract and per strike.

The convention ("naive GEX", as popularised by SqueezeMetrics and SpotGamma): customers sell calls and buy puts, so
dealers are long calls and short puts. Open interest does not say who is long, so this is an assumption, not a
measured position. Per contract, with a multiplier of 100 and spot S:

    GEX = side x gamma x OI x 100 x S^2        side: call +1, put -1
    DEX = side x delta x OI x 100 x S

A consequence people often miss: under this convention both legs are long delta (a call's delta is positive, and a
short put's is too), so net DEX is never negative and says nothing about direction. Which way dealers trade into a
move comes from gamma: long gamma (net GEX > 0) hedges against the move and damps it, short gamma (net GEX < 0)
hedges with it and amplifies it. To describe how put-heavy the open interest is, use ``put_call_delta_imbalance``.

GEX here is dollars per 1.00 (100%) move squared. For "dollars per 1% move", divide by 100.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MULTIPLIER = 100
CALL_SIGN = +1
PUT_SIGN = -1

CONVENTION_CAVEAT = 'Assumes dealers are long calls and short puts; open interest does not say who is long.'


def _is_call(contract_type: str) -> bool:
    t = str(contract_type).lower()
    if t in ('call', 'c'):
        return True
    if t in ('put', 'p'):
        return False
    raise ValueError(f"contract_type must be 'call' or 'put', got {contract_type!r}")


def side_sign(contract_type: str) -> int:
    return CALL_SIGN if _is_call(contract_type) else PUT_SIGN


def gamma_exposure(gamma: float, open_interest: float, spot: float, contract_type: str) -> float:
    """Signed dealer gamma exposure: side x gamma x OI x 100 x S^2."""
    return side_sign(contract_type) * (gamma * open_interest * MULTIPLIER * spot ** 2)


def delta_exposure(delta: float, open_interest: float, spot: float, contract_type: str) -> float:
    """Signed dealer delta exposure in dollars of underlying: side x delta x OI x 100 x S (>= 0 for both legs)."""
    return side_sign(contract_type) * (delta * open_interest * MULTIPLIER * spot)


def put_call_delta_imbalance(put_delta_usd: float, call_delta_usd: float) -> Tuple[float, Optional[float]]:
    """(|put $| - |call $|, |put $| / (|put $| + |call $|)). Above 0 / above 0.5 means put-heavy open interest.

    This describes open interest, not who holds it: a put-heavy book can be hedges as easily as bearish bets.
    """
    put, call = abs(put_delta_usd), abs(call_delta_usd)
    total = put + call
    return put - call, (put / total if total else None)


# ------------------------------------------------------------------------------------------ per-strike profile

def strike_profile(contracts: Iterable[Sequence], spot: float, as_of: date) -> List[Dict]:
    """One row per (expiry, strike) from chain rows.

    ``contracts`` rows: (expiry, strike, contract_type, open_interest, volume, gamma, delta). Missing numbers count
    as 0. Each output row has expiry, strike, dte, call/put OI, volume, GEX and DEX, net GEX and DEX, distance from
    spot in percent, and wall scores:

        call_wall_score = |call GEX| / max(0.01, |distance %|)      (and the same for puts and net)

    The score favours big gamma close to spot; ``levels.select_walls`` handles the at-the-money strike that this
    division would otherwise always pick.
    """
    by: Dict[Tuple[date, float], Dict] = {}
    for exp, strike, ctype, oi, volume, gamma, delta in contracts:
        if not strike:
            continue
        k = float(strike)
        oi = int(oi) if oi else 0
        key = (exp, k)
        row = by.get(key)
        if row is None:
            row = by[key] = {'expiry': exp, 'strike': k, 'dte': (exp - as_of).days,
                             'call_oi': 0, 'put_oi': 0, 'call_volume': 0, 'put_volume': 0,
                             'call_gex': 0.0, 'put_gex': 0.0, 'call_dex': 0.0, 'put_dex': 0.0}
        side = 'call' if _is_call(ctype) else 'put'
        row[f'{side}_oi'] += oi
        row[f'{side}_volume'] += int(volume) if volume else 0
        row[f'{side}_gex'] += gamma_exposure(float(gamma or 0.0), oi, spot, ctype)
        row[f'{side}_dex'] += delta_exposure(float(delta or 0.0), oi, spot, ctype)
    out = []
    for key in sorted(by, key=lambda x: (x[0], x[1])):
        row = by[key]
        row['net_gex'] = row['call_gex'] + row['put_gex']
        row['net_dex'] = row['call_dex'] + row['put_dex']
        row['distance_pct'] = (row['strike'] - spot) / spot * 100.0
        d = max(0.01, abs(row['distance_pct']))
        for side in ('call', 'put', 'net'):
            g = row[f'{side}_gex']
            row[f'{side}_wall_score'] = abs(g) / d if g != 0 else 0.0
        out.append(row)
    return out


def nearest_expiry(rows: Sequence[Dict], min_dte: int = 0) -> Optional[date]:
    """The first expiry with dte >= min_dte."""
    exps = [r['expiry'] for r in rows if r['dte'] >= min_dte]
    return min(exps) if exps else None


def collapse_strikes(rows: Sequence[Dict], *, expiries: Optional[Iterable[date]] = None,
                     dte_min: Optional[int] = None, dte_max: Optional[int] = None,
                     band_pct: float = 50.0) -> List[Dict]:
    """Sum the profile across expiries, one row per strike, strikes ascending.

    Keep rows by ``expiries`` or by a DTE range, and within ``band_pct`` of spot. Exposures and OI are summed, wall
    scores take the maximum, and distance the mean.
    """
    exp_set = set(expiries) if expiries is not None else None
    keep = [r for r in rows
            if (exp_set is None or r['expiry'] in exp_set)
            and (dte_min is None or r['dte'] >= dte_min)
            and (dte_max is None or r['dte'] <= dte_max)
            and abs(r['distance_pct']) <= band_pct]
    by: Dict[float, List[Dict]] = {}
    for r in keep:
        by.setdefault(float(r['strike']), []).append(r)
    out = []
    for k in sorted(by):
        g = by[k]
        row = {'strike': k}
        for col in ('call_gex', 'put_gex', 'net_gex', 'call_dex', 'put_dex', 'net_dex', 'call_oi', 'put_oi'):
            row[col] = sum(x[col] for x in g)
        for col in ('call_wall_score', 'put_wall_score', 'net_wall_score'):
            row[col] = max(x[col] for x in g)
        row['distance_pct'] = sum(x['distance_pct'] for x in g) / len(g)
        out.append(row)
    return out
