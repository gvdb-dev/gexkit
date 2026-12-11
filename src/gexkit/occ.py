"""OCC option symbols: parse them, and tell standard contracts from adjusted ones.

After a corporate action (a special dividend, a merger, a reverse split) the OCC "adjusts" the existing series. The
deliverable stops being 100 shares of the underlying (it becomes 100 shares plus cash, or 12 shares, or a basket),
and the series moves to a new root, usually the old root plus a digit: MOD -> MOD1, SOXS -> SOXS2. Chain data rarely
says so, so anything that treats these as ordinary 100-share contracts at the nominal strike is wrong. After one
such event the adjusted root held about 90% of the name's open interest, which is enough to invent a gamma wall.

Rule used here: a contract is standard when its root equals the underlying's ticker without the class-share dot
(BRK.B -> BRKB), or is a listed alias of it (index weeklies such as SPXW for SPX). Everything else is not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, Mapping, Optional, Tuple

_CONTRACT_RE = re.compile(r'^O:([A-Z0-9]+)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$')
_TAIL_LEN = 15   # YYMMDD + C/P + 8-digit strike

#: Roots that are standard series of an underlying although they differ from its ticker. Add one only after checking
#: that the root lists new expiries; adjusted series never do.
ROOT_ALIASES: Dict[str, Tuple[str, ...]] = {
    'SPX': ('SPXW',),
    'NDX': ('NDXP',),
    'RUT': ('RUTW',),
    'VIX': ('VIXW',),
}

#: Cash-settled index underlyings (SPY, QQQ and IWM are ETFs, not indexes).
INDEX_UNDERLYINGS: Tuple[str, ...] = ('SPX', 'NDX', 'RUT', 'VIX', 'XSP', 'DJX', 'OEX', 'XEO')


@dataclass(frozen=True)
class Contract:
    ticker: str
    root: str
    expiry: date
    option_type: str     # 'call' or 'put'
    strike: float

    @property
    def cp(self) -> str:
        return 'C' if self.option_type == 'call' else 'P'


def parse_contract(ticker: Optional[str]) -> Optional[Contract]:
    """'O:NVDA270319P00185000' -> Contract(root='NVDA', expiry=2027-03-19, option_type='put', strike=185.0).

    The 'O:' prefix is optional. None when the ticker is not an OCC symbol or its date is impossible.
    """
    t = (ticker or '').strip().upper()
    if t and not t.startswith('O:'):
        t = 'O:' + t
    m = _CONTRACT_RE.match(t)
    if not m:
        return None
    root, yy, mm, dd, cp, k = m.groups()
    try:
        expiry = date(2000 + int(yy), int(mm), int(dd))
    except ValueError:
        return None
    return Contract(t, root, expiry, 'call' if cp == 'C' else 'put', int(k) / 1000.0)


def format_contract(root: str, expiry: date, option_type: str, strike: float) -> str:
    """The inverse of parse_contract: ('AAPL', 2026-12-18, 'call', 200) -> 'O:AAPL261218C00200000'."""
    cp = {'call': 'C', 'c': 'C', 'put': 'P', 'p': 'P'}[option_type.lower()]
    return f'O:{root.upper()}{expiry:%y%m%d}{cp}{round(strike * 1000):08d}'


def option_root(ticker: Optional[str]) -> Optional[str]:
    """'O:MOD1261016C00030000' -> 'MOD1'; None when it is not an option symbol."""
    c = parse_contract(ticker)
    return c.root if c else None


def normalized_root(underlying: str) -> str:
    """The OCC root of an underlying's standard series: the ticker without the class-share dot, upper case."""
    return (underlying or '').replace('.', '').upper()


def standard_roots(underlying: str, aliases: Mapping[str, Tuple[str, ...]] = ROOT_ALIASES) -> Tuple[str, ...]:
    root = normalized_root(underlying)
    return (root,) + tuple(aliases.get(root, ()))


def is_standard_contract(ticker: str, underlying: str,
                         aliases: Mapping[str, Tuple[str, ...]] = ROOT_ALIASES) -> bool:
    """True for a plain 100-share series of ``underlying``; False for adjusted, foreign-root or malformed tickers."""
    root = option_root(ticker)
    return root is not None and root in standard_roots(underlying, aliases)


def build_root_index(underlyings: Iterable[str],
                     aliases: Mapping[str, Tuple[str, ...]] = ROOT_ALIASES) -> Dict[str, str]:
    """Standard root -> underlying for every known underlying (BRK.B -> 'BRKB', SPX -> 'SPX' and 'SPXW').

    A ticker's own root always wins over another ticker's alias, whatever the input order.
    """
    names = [u for u in underlyings if u]
    idx: Dict[str, str] = {}
    for u in names:
        idx.setdefault(normalized_root(u), u)
    for u in names:
        for alias in aliases.get(normalized_root(u), ()):
            idx.setdefault(alias, u)
    return idx


def resolve_underlying(ticker: str, root_index: Mapping[str, str],
                       aliases: Mapping[str, Tuple[str, ...]] = ROOT_ALIASES) -> Tuple[Optional[str], str]:
    """(underlying, status), status one of 'ok', 'adjusted', 'unmapped', 'malformed'.

    'adjusted' means the root is a known underlying's root plus trailing digits (MOD1 -> MOD): the underlying is
    returned so you can count what you drop, but the contract is not a standard one.
    """
    root = option_root(ticker)
    if root is None:
        return None, 'malformed'
    u = root_index.get(root)
    if u is None:
        base = root.rstrip('0123456789')
        if base and base != root and base in root_index:
            u = root_index[base]
    if u is None:
        return None, 'unmapped'
    return (u, 'ok') if is_standard_contract(ticker, u, aliases) else (u, 'adjusted')


def is_index_underlying(underlying: Optional[str]) -> bool:
    return bool(underlying) and str(underlying).upper() in INDEX_UNDERLYINGS
