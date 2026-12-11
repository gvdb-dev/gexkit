"""Options flow at the print level: OPRA condition codes, NBBO side, the tick test, and bought / sold labels.

Condition codes, as Polygon numbers them:

* 201-208 (cancel / late) and 247 (compression) are not prints at all.
* 232-236, 238, 239 and 246 are multi-leg trades; 237 and 240-245 are tied to a stock trade. Their price is a package
  price, so it says nothing about one leg's bid or ask.
* 219 is an intermarket sweep.

Side: one NBBO per print, the latest quote at or before the trade. With bid b, ask a and price p, ``ask_pos`` is
(p - b) / (a - b) clipped to [0, 1]. The print is a buy when p >= mid + eps, a sell when p <= mid - eps, and
two-sided in between, with eps = 5% of the spread. A missing, crossed, locked or stale quote gives 'unknown', never a
guess. Quotes on long-dated contracts update rarely, so the age limit is 60 s up to 60 DTE and 600 s beyond.

Pure functions: values in, values out.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

# ------------------------------------------------------------------------------------------ condition codes

EXCLUDED_CODES = frozenset(range(201, 209)) | {247}
MULTI_LEG_CODES = frozenset({232, 233, 234, 235, 236, 238, 239, 246})
STOCK_TIED_CODES = frozenset({237, 240, 241, 242, 243, 244, 245})
SWEEP_CODES = frozenset({219})
#: Electronic multi-leg executions (auto-electronic, auction, cross, vs single legs, auction vs single legs).
ELECTRONIC_MULTI_LEG_CODES = frozenset({232, 233, 234, 236, 238})
#: Floor multi-leg executions. A floor trade can be reported late, so the quote at print time is a weaker reference.
FLOOR_MULTI_LEG_CODES = frozenset({235, 239, 246})

Codes = Union[int, str, Iterable[int], None]


def parse_conditions(raw: Codes) -> Tuple[int, ...]:
    """'209' / '209,219' / 209 / [209, 219] / None / NaN -> a sorted tuple of unique ints."""
    if raw is None:
        return ()
    if isinstance(raw, float):
        return () if math.isnan(raw) else (int(raw),)
    if isinstance(raw, int):
        return (raw,)
    if isinstance(raw, str):
        return tuple(sorted({int(p) for p in raw.replace(' ', '').split(',') if p}))
    return tuple(sorted({int(c) for c in raw}))


def _hits(codes: Codes, table: frozenset) -> bool:
    return any(c in table for c in parse_conditions(codes))


def is_excluded(codes: Codes) -> bool:
    """A cancel / late or compression code: the trade is not a print."""
    return _hits(codes, EXCLUDED_CODES)


def is_multi_leg(codes: Codes) -> bool:
    return _hits(codes, MULTI_LEG_CODES)


def is_stock_tied(codes: Codes) -> bool:
    return _hits(codes, STOCK_TIED_CODES)


def is_sweep(codes: Codes) -> bool:
    return _hits(codes, SWEEP_CODES)


COND_DROP, COND_PACKAGE, COND_NORMAL = 'drop', 'package', 'normal'


def condition_class(codes: Codes) -> str:
    """'drop' (not a print), 'package' (multi-leg or stock-tied price) or 'normal'. Drop wins over package."""
    parsed = parse_conditions(codes)
    if any(c in EXCLUDED_CODES for c in parsed):
        return COND_DROP
    if any(c in MULTI_LEG_CODES or c in STOCK_TIED_CODES for c in parsed):
        return COND_PACKAGE
    return COND_NORMAL


# ------------------------------------------------------------------------------------------ per-print values

def premium(price: float, size: float, multiplier: float = 100.0) -> float:
    """Premium in dollars: price x size x 100 for a standard contract."""
    return float(price) * float(size) * multiplier


def dte_days(session_date: date, expiry: date) -> int:
    """Calendar days to expiry; 0 on expiry day."""
    return (expiry - session_date).days


def moneyness(option_type: str, strike: float, ref_price: Optional[float]) -> Optional[str]:
    """'OTM', 'ITM' or 'ATM' against a reference price (usually the underlying's close); None without one."""
    if ref_price is None or not math.isfinite(float(ref_price)) or float(ref_price) <= 0:
        return None
    k, s = float(strike), float(ref_price)
    if k == s:
        return 'ATM'
    if option_type == 'call':
        return 'OTM' if k > s else 'ITM'
    return 'OTM' if k < s else 'ITM'


# ------------------------------------------------------------------------------------------ NBBO side

@dataclass(frozen=True)
class SideParams:
    spread_eps_frac: float = 0.05        # dead band around mid, as a fraction of the spread
    max_quote_age_s: float = 60.0        # for DTE <= quote_age_dte_cutoff (or unknown DTE)
    max_quote_age_long_s: float = 600.0  # for DTE > quote_age_dte_cutoff
    quote_age_dte_cutoff: int = 60
    bought_min_pct: int = 61             # contract-day ask % >= this -> bought
    sold_max_pct: int = 39               # contract-day ask % <= this -> sold

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


DEFAULT_PARAMS = SideParams()

SIDE_BUY, SIDE_SELL, SIDE_TWO_SIDED, SIDE_UNKNOWN = 'buy', 'sell', 'two_sided', 'unknown'


@dataclass(frozen=True)
class SideResult:
    side: str
    ask_pos: Optional[float]
    unknown_reason: Optional[str]   # 'no_quote', 'crossed', 'locked', 'stale', 'quote_after_print' or None


def ask_pos(price: float, bid: float, ask: float) -> Optional[float]:
    """(p - b) / (a - b) clipped to [0, 1]; None when the spread is not positive."""
    spread = float(ask) - float(bid)
    if not spread > 0:
        return None
    return min(1.0, max(0.0, (float(price) - float(bid)) / spread))


def quote_age_limit_s(dte: Optional[int], params: SideParams = DEFAULT_PARAMS) -> float:
    if dte is not None and int(dte) > params.quote_age_dte_cutoff:
        return float(params.max_quote_age_long_s)
    return float(params.max_quote_age_s)


def classify_side(price: float, bid: Optional[float], ask: Optional[float], print_ns: int,
                  quote_ns: Optional[int], params: SideParams = DEFAULT_PARAMS,
                  dte: Optional[int] = None) -> SideResult:
    """NBBO side of one print. A quote exactly at the age limit still counts; older is stale."""
    if bid is None or ask is None or quote_ns is None:
        return SideResult(SIDE_UNKNOWN, None, 'no_quote')
    b, a, p = float(bid), float(ask), float(price)
    if not (math.isfinite(b) and math.isfinite(a)) or a <= 0 or b < 0:
        return SideResult(SIDE_UNKNOWN, None, 'no_quote')
    if quote_ns > print_ns:
        return SideResult(SIDE_UNKNOWN, None, 'quote_after_print')
    if print_ns - quote_ns > quote_age_limit_s(dte, params) * 1e9:
        return SideResult(SIDE_UNKNOWN, None, 'stale')
    if b > a:
        return SideResult(SIDE_UNKNOWN, None, 'crossed')
    if b == a:
        return SideResult(SIDE_UNKNOWN, None, 'locked')
    spread = a - b
    mid = (a + b) / 2.0
    eps = params.spread_eps_frac * spread
    pos = ask_pos(p, b, a)
    if p >= mid + eps:
        return SideResult(SIDE_BUY, pos, None)
    if p <= mid - eps:
        return SideResult(SIDE_SELL, pos, None)
    return SideResult(SIDE_TWO_SIDED, pos, None)


@dataclass(frozen=True)
class PrintSide:
    side: str
    ask_pos: Optional[float]        # volume-weighted over the price levels
    unknown_reason: Optional[str]
    buy_volume: Optional[int]       # None when the side is unknown
    sell_volume: Optional[int]
    two_sided_volume: Optional[int]


def classify_print(levels: Sequence[Tuple[float, int]], bid: Optional[float], ask: Optional[float], print_ns: int,
                   quote_ns: Optional[int], params: SideParams = DEFAULT_PARAMS,
                   dte: Optional[int] = None) -> PrintSide:
    """Side of a print made of several fills [(price, size), ...] against one NBBO.

    The print's side comes from its volume-weighted price; the buy / sell / two-sided volumes classify each price
    level separately, so totals over a day stay volume-exact.
    """
    total = sum(int(sz) for _, sz in levels)
    if total <= 0:
        return PrintSide(SIDE_UNKNOWN, None, 'no_quote', None, None, None)
    vwap = sum(float(p) * int(sz) for p, sz in levels) / total
    head = classify_side(vwap, bid, ask, print_ns, quote_ns, params, dte)
    if head.side == SIDE_UNKNOWN:
        return PrintSide(SIDE_UNKNOWN, None, head.unknown_reason, None, None, None)
    vol = {SIDE_BUY: 0, SIDE_SELL: 0, SIDE_TWO_SIDED: 0}
    pos_w = 0.0
    for p, sz in levels:
        r = classify_side(p, bid, ask, print_ns, quote_ns, params, dte)
        vol[r.side] += int(sz)
        pos_w += float(r.ask_pos) * int(sz)
    return PrintSide(head.side, pos_w / total, None, vol[SIDE_BUY], vol[SIDE_SELL], vol[SIDE_TWO_SIDED])


# ------------------------------------------------------------------------------------------ tick test

@dataclass(frozen=True)
class TickRef:
    price: float
    ts_ns: int
    side: str


def tick_side(price: float, ts_ns: int, codes: Codes, ref: Optional[TickRef], dte: Optional[int] = None,
              correction: int = 0, params: SideParams = DEFAULT_PARAMS) -> Tuple[Optional[str], Optional[TickRef]]:
    """(side, new_ref) for one print of one contract, fed in time order, when you have no quotes.

    An uptick is a buy, a downtick a sell, and an unchanged price keeps the previous side. Returns side None for a
    print to drop (excluded code or a correction), 'unknown' for a package price, an out-of-order print, the first
    print, or a reference older than the quote-age limit.
    """
    if correction:
        return None, ref
    cls = condition_class(codes)
    if cls == COND_DROP:
        return None, ref
    if cls == COND_PACKAGE:
        return SIDE_UNKNOWN, ref
    p = float(price)
    if ref is not None and ts_ns < ref.ts_ns:
        return SIDE_UNKNOWN, ref
    if ref is None or (ts_ns - ref.ts_ns) > quote_age_limit_s(dte, params) * 1e9:
        return SIDE_UNKNOWN, TickRef(p, ts_ns, SIDE_UNKNOWN)
    side = SIDE_BUY if p > ref.price else SIDE_SELL if p < ref.price else ref.side
    return side, TickRef(p, ts_ns, side)


# ------------------------------------------------------------------------------------------ contract-day label

def round_half_up(x: float) -> int:
    return int(math.floor(float(x) + 0.5))


def ask_pct(buy_volume: float, sell_volume: float, two_sided_volume: float) -> Optional[int]:
    """Buy volume as a whole percent of classified volume (unknown-side volume left out); None if nothing is
    classified. Rounded half up, so the number shown and the label always agree."""
    classified = float(buy_volume) + float(sell_volume) + float(two_sided_volume)
    if classified <= 0:
        return None
    return round_half_up(100.0 * float(buy_volume) / classified)


LABEL_BOUGHT, LABEL_SOLD, LABEL_TWO_WAY, LABEL_UNKNOWN = 'bought', 'sold', 'two_way', 'unknown'


def label(pct: Optional[float], params: SideParams = DEFAULT_PARAMS) -> str:
    """'bought' at 61% or more, 'sold' at 39% or less, else 'two_way'; 'unknown' without a percent."""
    if pct is None:
        return LABEL_UNKNOWN
    p = round_half_up(pct)
    if p >= params.bought_min_pct:
        return LABEL_BOUGHT
    if p <= params.sold_max_pct:
        return LABEL_SOLD
    return LABEL_TWO_WAY


def display_label(lbl: str, option_type: str) -> str:
    """Sold calls read better as 'written'."""
    return 'written' if lbl == LABEL_SOLD and option_type == 'call' else lbl


DIR_BULLISH, DIR_BEARISH, DIR_TWO_WAY, DIR_UNKNOWN = 'bullish', 'bearish', 'two_way', 'unknown'


def direction(option_type: str, lbl: str) -> str:
    """Calls bought or puts sold are bullish; puts bought or calls written are bearish."""
    if lbl == LABEL_TWO_WAY:
        return DIR_TWO_WAY
    if lbl == LABEL_BOUGHT:
        return DIR_BULLISH if option_type == 'call' else DIR_BEARISH
    if lbl == LABEL_SOLD:
        return DIR_BEARISH if option_type == 'call' else DIR_BULLISH
    return DIR_UNKNOWN
