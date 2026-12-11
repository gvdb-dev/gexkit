"""Gamma walls, the gamma flip, gamma max pain, pin zones and the gamma regime, from a per-strike profile.

Input: rows from ``exposure.collapse_strikes`` (one per strike, with call/put/net GEX and DEX, wall scores and
distance from spot). Everything here is pure arithmetic on those rows.

Thresholds differ by kind of underlying, because an index ETF's strikes are packed far tighter (in percent of
spot) than a single stock's and its gamma is far larger. ``AssetProfile`` holds them; ``profile_for(symbol)`` picks
one from short default lists, which you can replace.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional

import numpy as np

from .exposure import put_call_delta_imbalance


@dataclass(frozen=True)
class AssetProfile:
    name: str
    near_atm_band: float        # fraction of spot used for the flip, max pain and net GEX at spot
    pin_band_pct: float         # a pin must sit within this % of spot
    pin_cluster_pct: float      # strikes within this % of the strongest pin strike form one cluster
    pin_floor: float            # minimum |call GEX| + |put GEX| for a pin strike
    neutral_band: float         # |spot - flip| / spot below this -> NEUTRAL
    strong_gex_floor: float     # |GEX at spot| above this near the flip -> 'transition_with_pressure'


INDEX = AssetProfile('index', 0.06, 0.25, 0.25, 5e6, 0.0025, 1e6)
HIGH_BETA = AssetProfile('high_beta', 0.11, 0.60, 0.50, 1e6, 0.005, 5e5)
STOCK = AssetProfile('stock', 0.085, 0.40, 0.50, 5e5, 0.005, 5e5)

INDEX_SYMBOLS = frozenset({'SPY', 'QQQ', 'IWM', 'DIA', 'XLF', 'XLE', 'XLV', 'XLK', 'XLI', 'XLY', 'XLP', 'XLU',
                           'XLB', 'XLRE', 'XLC', 'SPX', 'NDX', 'RUT'})
HIGH_BETA_SYMBOLS = frozenset({'TSLA', 'NVDA', 'AMD', 'COIN', 'MSTR', 'GME', 'AMC'})

LOW_MAGNITUDE_GEX = 1e5      # |GEX at spot| below this is too small to call a regime


def profile_for(symbol: str, index_symbols: Iterable[str] = INDEX_SYMBOLS,
                high_beta_symbols: Iterable[str] = HIGH_BETA_SYMBOLS) -> AssetProfile:
    s = (symbol or '').upper()
    if s in set(index_symbols):
        return INDEX
    if s in set(high_beta_symbols):
        return HIGH_BETA
    return STOCK


# ------------------------------------------------------------------------------------------ walls

WALL_BAND_PCT = 10.0
MAX_WALLS_PER_SIDE = 2


def min_wall_distance_pct(atr: Optional[float], spot: Optional[float], atr_mult: float = 0.5) -> Optional[float]:
    """``atr_mult`` x ATR as a percent of spot, a sensible minimum distance for a wall; None without inputs."""
    if atr is None or spot is None or float(atr) <= 0 or float(spot) <= 0:
        return None
    return atr_mult * float(atr) / float(spot) * 100.0


def atm_strike(strikes: Iterable[float], spot: float) -> Optional[float]:
    """The strike nearest spot; a tie goes to the lower strike."""
    ks = sorted(float(k) for k in strikes)
    return min(ks, key=lambda k: (abs(k - spot), k)) if ks else None


def _strength(score: float, p70: float, p80: float, rel: float) -> Optional[str]:
    if score >= p80 and rel >= 0.75:
        return 'strong'
    if score >= p70 and rel >= 0.50:
        return 'medium'
    return None


def _side_walls(rows: List[Mapping], side: str, max_walls: int) -> List[Dict]:
    key = f'{side}_wall_score'
    scores = [float(r[key]) for r in rows]
    if not scores:
        return []
    p70, p80, best = float(np.percentile(scores, 70)), float(np.percentile(scores, 80)), max(scores)
    walls = []
    for r in rows:
        score = float(r[key])
        if score < p80:
            continue
        strength = _strength(score, p70, p80, score / best if best > 0 else 0.0)
        if strength is None:
            continue
        walls.append({'strike': float(r['strike']), 'strength': strength, 'score': score,
                      'gex': float(r.get(f'{side}_gex') or 0.0), 'dex': float(r.get(f'{side}_dex') or 0.0),
                      'distance_pct': float(r['distance_pct'])})
    walls.sort(key=lambda w: (-w['score'], abs(w['distance_pct'])))
    return walls[:max_walls]


def select_walls(strikes: Iterable[Mapping], spot: float, min_distance_pct: Optional[float] = None,
                 band_pct: float = WALL_BAND_PCT, max_walls: int = MAX_WALLS_PER_SIDE) -> Dict[str, List[Dict]]:
    """{'call_walls': [...], 'put_walls': [...]}, each wall {strike, strength, score, gex, dex, distance_pct}.

    The wall score divides by distance from spot, so taken naively the at-the-money strike nearly always wins, on
    both sides at once. The rules here stop that:

    * a call wall is above spot and a put wall below it, so one strike can never be both;
    * the at-the-money strike is never a wall, and a wall must be at least ``min_distance_pct`` away
      (``min_wall_distance_pct`` gives half an ATR);
    * candidates are within ``band_pct`` of spot with a positive score on their side;
    * per side: the score must reach the 80th percentile, then it is 'strong' at 75% or more of the side's best
      score, or 'medium' (70th percentile and 50% of the best); anything else is not a wall;
    * at most ``max_walls`` per side, best score first.
    """
    rows = [r for r in strikes if r.get('strike') is not None]
    spot = float(spot)
    atm = atm_strike((r['strike'] for r in rows), spot)
    floor = float(min_distance_pct) if min_distance_pct is not None else 0.0

    def eligible(r) -> bool:
        d = abs(float(r['distance_pct']))
        return float(r['strike']) != atm and floor <= d <= band_pct

    calls = [r for r in rows if eligible(r) and float(r['strike']) > spot and float(r.get('call_wall_score') or 0) > 0]
    puts = [r for r in rows if eligible(r) and float(r['strike']) < spot and float(r.get('put_wall_score') or 0) > 0]
    return {'call_walls': _side_walls(calls, 'call', max_walls), 'put_walls': _side_walls(puts, 'put', max_walls)}


# ------------------------------------------------------------------------------------------ flip and net GEX

def _near_atm(strikes: List[Mapping], spot: float, profile: AssetProfile) -> List[Mapping]:
    near = [s for s in strikes if abs(s['strike'] / spot - 1.0) <= profile.near_atm_band]
    return sorted(near or strikes, key=lambda x: x['strike'])


def net_gex_curve(strikes: List[Mapping], spot: float, profile: AssetProfile = STOCK) -> Callable[[float], float]:
    """f(S): net GEX interpolated linearly between the near-the-money strikes either side of S.

    At a strike it returns that strike's value; outside the strike range, the closest strike's.
    """
    near = _near_atm(strikes, spot, profile)

    def f(s: float) -> float:
        if not near:
            return 0.0
        lower = upper = None
        for row in near:
            if row['strike'] <= s:
                lower = row
            if row['strike'] >= s and upper is None:
                upper = row
                break
        if lower is not None and lower['strike'] == s:
            return lower['net_gex']
        if upper is not None and upper['strike'] == s:
            return upper['net_gex']
        if lower is not None and upper is not None:
            w = (s - lower['strike']) / (upper['strike'] - lower['strike'])
            return lower['net_gex'] + w * (upper['net_gex'] - lower['net_gex'])
        return min(near, key=lambda r: abs(r['strike'] - s))['net_gex']

    return f


def gamma_flip(strikes: List[Mapping], spot: float, profile: AssetProfile = STOCK) -> Optional[float]:
    """Where net GEX crosses zero between adjacent near-the-money strikes, the crossing nearest spot (2 dp).

    With no crossing, the near-the-money strike whose net GEX is closest to zero. None without strikes.
    """
    near = _near_atm(strikes, spot, profile)
    if not near:
        return None
    f = net_gex_curve(strikes, spot, profile)
    crossings = []
    for a, b in zip(near, near[1:]):
        g1, g2 = f(a['strike']), f(b['strike'])
        if (g1 < 0 < g2) or (g1 > 0 > g2):
            level = a['strike'] + (b['strike'] - a['strike']) * abs(g1) / (abs(g1) + abs(g2))
            crossings.append(level)
    if crossings:
        return round(min(crossings, key=lambda x: abs(x - spot)), 2)
    return min(near, key=lambda r: abs(f(r['strike'])))['strike']


def gamma_max_pain(strikes: List[Mapping], spot: float, profile: AssetProfile = STOCK) -> Optional[float]:
    """The near-the-money strike S minimising sum max(S - K, 0) |call GEX_K| + max(K - S, 0) |put GEX_K|.

    Weighted by gamma exposure rather than open interest, so it reflects where hedging is concentrated. The first
    minimum in strike order wins.
    """
    near = [s for s in strikes if abs(s['strike'] / spot - 1.0) <= profile.near_atm_band]
    if not near:
        return None
    best, best_loss = None, float('inf')
    for c in near:
        s_ = c['strike']
        loss = sum(max(s_ - k['strike'], 0) * abs(k.get('call_gex', 0)) +
                   max(k['strike'] - s_, 0) * abs(k.get('put_gex', 0)) for k in near)
        if loss < best_loss:
            best, best_loss = s_, loss
    return round(best, 2) if best is not None else None


# ------------------------------------------------------------------------------------------ pin zone

def pin_zone(strikes: List[Mapping], spot: float, profile: AssetProfile = STOCK) -> Optional[Dict]:
    """A strike (or cluster of strikes) near spot with heavy two-sided gamma, |call GEX| + |put GEX|, or None.

    Candidates sit within ``pin_band_pct`` of spot, reach 80% of the strongest strike and the ``pin_floor``.
    Candidates within ``pin_cluster_pct`` of the strongest form a cluster centred on their weighted mean. A four-point
    score gives the confidence; only MED and HIGH are returned.
    """
    if not strikes:
        return None
    data = sorted(({'strike': s['strike'], 'strength': abs(s['call_gex']) + abs(s['put_gex']),
                    'distance_pct': abs((s['strike'] - spot) / spot) * 100} for s in strikes),
                  key=lambda x: x['strength'], reverse=True)
    top = data[0]['strength']
    if top == 0:
        return None
    cands = [s for s in data if s['distance_pct'] <= profile.pin_band_pct and s['strength'] >= 0.8 * top
             and s['strength'] >= profile.pin_floor]
    if not cands:
        return None
    primary = cands[0]
    cluster = [primary] + [s for s in cands[1:]
                           if abs((s['strike'] - primary['strike']) / spot) * 100 <= profile.pin_cluster_pct]
    if len(cluster) == 1:
        kind, pin_strike, center, strength = 'single', primary['strike'], primary['strike'], primary['strength']
    else:
        total = sum(s['strength'] for s in cluster)
        kind, pin_strike = 'cluster', None
        center = sum(s['strike'] * s['strength'] for s in cluster) / total
        strength = total
    dist = abs((center - spot) / spot) * 100
    score = (int(dist <= profile.pin_band_pct) + int(strength >= 0.8 * top) + int(strength >= profile.pin_floor)
             + int(kind == 'cluster' and strength > primary['strength'] * 1.3))
    if score < 2:
        return None
    return {
        'pin_strike': pin_strike, 'pin_center': center,
        'pin_band_low': center * (1 - profile.pin_cluster_pct / 100),
        'pin_band_high': center * (1 + profile.pin_cluster_pct / 100),
        'pin_strength_pct_of_max': strength / top * 100, 'pin_type': kind,
        'pin_confidence': 'HIGH' if score >= 3 else 'MED', 'cluster_strength': strength,
        'distance_from_spot_pct': dist,
    }


# ------------------------------------------------------------------------------------------ regime

POSITIVE_GEX, NEGATIVE_GEX, NEUTRAL, UNKNOWN = 'POSITIVE_GEX', 'NEGATIVE_GEX', 'NEUTRAL', 'UNKNOWN'


def flip_distance_pct(spot: float, flip: float) -> float:
    return abs(float(spot) - float(flip)) / float(spot) * 100.0


@dataclass(frozen=True)
class Regime:
    regime: str                     # POSITIVE_GEX, NEGATIVE_GEX, NEUTRAL or UNKNOWN
    stability: str                  # FRAGILE (< 0.5% from the flip), MODERATE (< 2%), STABLE, or UNKNOWN
    flip_distance_pct: Optional[float]
    confidence: str                 # HIGH when the GEX sign agrees with the side of the flip spot is on
    neutral_reason: Optional[str]   # low_magnitude, pin_zone, transition_with_pressure, flip_distance


def classify_regime(spot: float, flip: Optional[float], net_gex_at_spot: float,
                    profile: AssetProfile = STOCK, pin: Optional[Mapping] = None) -> Regime:
    """Positive gamma (hedging damps moves), negative gamma (hedging amplifies them) or neutral.

    In order: tiny GEX at spot -> NEUTRAL 'low_magnitude'; a HIGH-confidence pin -> NEUTRAL 'pin_zone'; spot within
    the profile's neutral band of the flip -> NEUTRAL; else the sign of GEX at spot.
    """
    if flip is None:
        return Regime(UNKNOWN, UNKNOWN, None, UNKNOWN, None)
    dist = flip_distance_pct(spot, flip)
    stability = 'FRAGILE' if dist < 0.5 else 'MODERATE' if dist < 2.0 else 'STABLE'
    g = net_gex_at_spot
    side = np.sign(spot - flip)
    confidence = 'HIGH' if abs(g) < LOW_MAGNITUDE_GEX or np.sign(g) == side else 'LOW'
    if abs(g) < LOW_MAGNITUDE_GEX:
        return Regime(NEUTRAL, stability, dist, confidence, 'low_magnitude')
    if pin and pin.get('pin_confidence') == 'HIGH':
        return Regime(NEUTRAL, stability, dist, confidence, 'pin_zone')
    if abs(spot - flip) / spot < profile.neutral_band:
        reason = 'transition_with_pressure' if abs(g) >= profile.strong_gex_floor else 'flip_distance'
        return Regime(NEUTRAL, stability, dist, confidence, reason)
    return Regime(POSITIVE_GEX if g > 0 else NEGATIVE_GEX, stability, dist, confidence, None)


def regime_vs_flip(price: Optional[float], flip: Optional[float]) -> Optional[str]:
    """The simple version: above the flip is POSITIVE_GEX, below NEGATIVE_GEX, on it NEUTRAL."""
    if price is None or flip is None:
        return None
    return POSITIVE_GEX if price > flip else NEGATIVE_GEX if price < flip else NEUTRAL


# ------------------------------------------------------------------------------------------ everything at once

def gamma_levels(strikes: List[Mapping], spot: float, symbol: Optional[str] = None,
                 profile: Optional[AssetProfile] = None, min_distance_pct: Optional[float] = None) -> Optional[Dict]:
    """Every level in one dict, or None when no strike has a wall score.

    ``strikes`` comes from ``exposure.collapse_strikes``. Give ``symbol`` (to pick a profile) or ``profile``.
    """
    if not strikes or not any(s['call_wall_score'] > 0 or s['put_wall_score'] > 0 for s in strikes):
        return None
    profile = profile or profile_for(symbol or '')
    walls = select_walls(strikes, spot, min_distance_pct)
    f = net_gex_curve(strikes, spot, profile)
    flip = gamma_flip(strikes, spot, profile)
    at_spot = f(spot)
    pin = pin_zone(strikes, spot, profile)
    reg = classify_regime(spot, flip, at_spot, profile, pin)
    atm = min(strikes, key=lambda s: abs(s['strike'] - spot))
    imbalance, ratio = put_call_delta_imbalance(sum(abs(s['put_dex']) for s in strikes),
                                                sum(abs(s['call_dex']) for s in strikes))
    return {
        'spot': spot, 'profile': profile.name,
        'gamma_flip': flip, 'gamma_max_pain': gamma_max_pain(strikes, spot, profile),
        'net_gex_at_spot': at_spot, 'net_dex': sum(s['net_dex'] for s in strikes),
        'put_call_delta_imbalance_usd': imbalance, 'put_call_delta_ratio': ratio,
        'atm_strike': atm['strike'], 'atm_net_gex': atm['net_gex'],
        'regime': reg.regime, 'regime_stability': reg.stability, 'regime_confidence': reg.confidence,
        'neutral_reason': reg.neutral_reason, 'flip_distance_pct': reg.flip_distance_pct,
        'call_walls': walls['call_walls'], 'put_walls': walls['put_walls'],
        'pin': pin,
    }
