from datetime import date

from gexkit import flow as F
from gexkit import occ


def test_parse_and_format():
    c = occ.parse_contract('O:NVDA270319P00185000')
    assert (c.root, c.expiry, c.option_type, c.strike, c.cp) == ('NVDA', date(2027, 3, 19), 'put', 185.0, 'P')
    assert occ.parse_contract('nvda270319p00185000') == c
    assert occ.format_contract('NVDA', date(2027, 3, 19), 'put', 185) == 'O:NVDA270319P00185000'
    assert occ.format_contract('SPY', date(2026, 12, 18), 'C', 602.5) == 'O:SPY261218C00602500'
    assert occ.parse_contract('O:AAPL261332C00100000') is None
    assert occ.parse_contract('AAPL') is None


def test_standard_vs_adjusted():
    assert occ.is_standard_contract('O:BRKB261218C00500000', 'BRK.B')
    assert occ.is_standard_contract('O:SPXW261218P05000000', 'SPX')
    assert not occ.is_standard_contract('O:MOD1261016C00030000', 'MOD')
    idx = occ.build_root_index(['MOD', 'SPX', 'BRK.B'])
    assert occ.resolve_underlying('O:MOD1261016C00030000', idx) == ('MOD', 'adjusted')
    assert occ.resolve_underlying('O:SPXW261218P05000000', idx) == ('SPX', 'ok')
    assert occ.resolve_underlying('O:ZZZ261218P00005000', idx) == (None, 'unmapped')
    assert occ.resolve_underlying('junk', idx) == (None, 'malformed')


def test_conditions():
    assert F.parse_conditions('219, 209') == (209, 219)
    assert F.parse_conditions(float('nan')) == ()
    assert F.is_excluded('205') and F.is_sweep([219]) and F.is_multi_leg(233) and F.is_stock_tied('240')
    assert F.condition_class('247,233') == F.COND_DROP
    assert F.condition_class('233') == F.COND_PACKAGE
    assert F.condition_class('') == F.COND_NORMAL


NS = 10**18


def test_classify_side_band_and_failures():
    # bid 1.00, ask 1.20: mid 1.10, eps 0.01
    assert F.classify_side(1.11, 1.0, 1.2, NS, NS).side == F.SIDE_BUY
    assert F.classify_side(1.105, 1.0, 1.2, NS, NS).side == F.SIDE_TWO_SIDED
    assert F.classify_side(1.09, 1.0, 1.2, NS, NS).side == F.SIDE_SELL
    assert F.classify_side(1.1, 1.2, 1.0, NS, NS).unknown_reason == 'crossed'
    assert F.classify_side(1.1, 1.1, 1.1, NS, NS).unknown_reason == 'locked'
    assert F.classify_side(1.1, 1.0, 1.2, NS, NS + 1).unknown_reason == 'quote_after_print'
    assert F.classify_side(1.1, 1.0, 1.2, NS, NS - 61 * 10**9, dte=30).unknown_reason == 'stale'
    assert F.classify_side(1.15, 1.0, 1.2, NS, NS - 61 * 10**9, dte=90).side == F.SIDE_BUY   # long-dated: 600 s
    assert F.classify_side(1.15, 1.0, 1.2, NS, NS - 60 * 10**9, dte=30).side == F.SIDE_BUY   # exactly at the limit


def test_classify_print_splits_volume():
    r = F.classify_print([(1.18, 30), (1.02, 10)], 1.0, 1.2, NS, NS)
    assert (r.side, r.buy_volume, r.sell_volume, r.two_sided_volume) == (F.SIDE_BUY, 30, 10, 0)


def test_tick_side():
    s, ref = F.tick_side(1.0, NS, '', None)
    assert s == F.SIDE_UNKNOWN
    s, ref = F.tick_side(1.1, NS + 1, '', ref)
    assert s == F.SIDE_BUY
    s, ref = F.tick_side(1.1, NS + 2, '', ref)
    assert s == F.SIDE_BUY                                   # unchanged price keeps the side
    assert F.tick_side(1.0, NS + 3, '205', ref) == (None, ref)
    assert F.tick_side(1.0, NS + 3, '233', ref) == (F.SIDE_UNKNOWN, ref)


def test_labels():
    assert F.ask_pct(61, 39, 0) == 61 and F.label(61) == F.LABEL_BOUGHT
    assert F.label(60.5) == F.LABEL_BOUGHT                  # rounds half up
    assert F.label(39) == F.LABEL_SOLD and F.label(40) == F.LABEL_TWO_WAY
    assert F.ask_pct(0, 0, 0) is None and F.label(None) == F.LABEL_UNKNOWN
    assert F.display_label(F.LABEL_SOLD, 'call') == 'written'
    assert F.direction('put', F.LABEL_SOLD) == F.DIR_BULLISH
    assert F.direction('call', F.LABEL_SOLD) == F.DIR_BEARISH
    assert F.moneyness('put', 95, 100) == 'OTM' and F.moneyness('call', 95, 100) == 'ITM'
