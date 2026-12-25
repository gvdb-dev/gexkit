# gexkit

[![PyPI](https://img.shields.io/pypi/v/gexkit)](https://pypi.org/project/gexkit/)

Options gamma exposure (GEX) and dealer positioning levels as plain Python functions: gamma walls, the gamma flip, gamma max pain, pin zones and the gamma regime. Also included: options flow side classification, OCC symbol handling, and vectorised Black-Scholes with discrete dividends.

No database, no API client, no framework. You bring an options chain (strike, type, open interest, gamma, delta); you get numbers back.

```bash
pip install gexkit
```

```python
from datetime import date
from gexkit import exposure, levels

# (expiry, strike, 'call'|'put', open_interest, volume, gamma, delta), from any data source
chain = [
    (date(2026, 12, 18), 600.0, 'call', 41_250, 9_800, 0.0123, 0.52),
    (date(2026, 12, 18), 600.0, 'put',  38_900, 7_100, 0.0121, -0.48),
    # ...
]
spot = 601.35

rows = exposure.strike_profile(chain, spot, as_of=date(2026, 12, 10))
strikes = exposure.collapse_strikes(rows, dte_max=7)
out = levels.gamma_levels(strikes, spot, symbol='SPY')

out['gamma_flip']        # price where net GEX crosses zero
out['regime']            # 'POSITIVE_GEX', 'NEGATIVE_GEX' or 'NEUTRAL'
out['call_walls']        # [{'strike': ..., 'strength': 'strong' | 'medium', 'score': ..., ...}]
out['put_walls']
out['pin']               # None, or the pin strike, band and confidence
```

No greeks in your data? Compute them from prices:

```python
from gexkit import bs
iv = bs.implied_vol(mid_prices, spot, strikes, T, r, cp, pv_div=pv)
gamma = bs.bs_gamma(spot, strikes, T, r, iv)
delta = bs.bs_delta(spot, strikes, T, r, iv, cp)
```

## Status

Beta. The rules have run daily on a full US options universe for months; the package around them is new.

## What's in it

| Module | What it does |
| --- | --- |
| `exposure` | Dealer GEX and DEX per contract, per strike profile, wall scores, collapse across expiries |
| `levels` | Gamma walls, gamma flip, gamma max pain, pin zones, regime (positive / negative / neutral gamma) |
| `bs` | Black-Scholes price, delta, gamma and implied volatility over whole arrays, with escrowed discrete dividends and a point-in-time dividend forecast |
| `flow` | OPRA condition codes, NBBO buy / sell side per print, tick test, bought / sold / two-way labels, bullish / bearish direction |
| `occ` | Parse and build OCC symbols (`O:NVDA270319P00185000`), and spot adjusted series |

## The convention, stated plainly

GEX here uses the common "naive" convention: **dealers are long calls and short puts**, because customers are assumed to sell calls and buy puts. Open interest does not say who is long, so this is an assumption, not a measured position. Per contract:

```
GEX = side x gamma x OI x 100 x spot^2      side: call +1, put -1
DEX = side x delta x OI x 100 x spot
```

GEX is in dollars per 1.00 (100%) move squared; divide by 100 for dollars per 1% move.

Positive net GEX means dealers are modelled long gamma: their hedging sells rallies and buys dips, which tends to damp moves. Negative net GEX means short gamma: hedging chases the move.

One consequence people often miss: under this convention **both legs are long delta** for the dealer, so net DEX is never negative and says nothing about direction. To see how put-heavy the open interest is, use `put_call_delta_imbalance`.

## Fixes for mistakes that are easy to make

These are the reasons this exists rather than a twenty-line notebook.

- **Walls that are always at the money.** The usual wall score is |GEX| / distance from spot, so the strike nearest spot scores about 20 times one 1% away and wins on both sides at once. `select_walls` keeps call walls above spot and put walls below it, never uses the at-the-money strike, can require a minimum distance (half an ATR is a good default), and grades walls as strong or medium against the other strikes on their own side.
- **Adjusted contracts counted as normal ones.** After a special dividend or merger, the OCC moves a series to a new root (MOD becomes MOD1) with a non-standard deliverable. Treating those as 100 shares at the nominal strike can put most of a name's open interest in the wrong place. `occ.is_standard_contract` and `occ.resolve_underlying` catch them.
- **Package prices read as single-leg trades.** Multi-leg and stock-tied prints (OPRA codes 232-246) are priced as a package, so their price says nothing about one leg's bid or ask. `flow.condition_class` separates them, and drops cancels and compression trades (201-208, 247) entirely.
- **Guessing the side.** A crossed, locked, missing or stale quote gives `unknown`, never a guess. Long-dated contracts get a longer quote-age limit (600 s beyond 60 days to expiry, 60 s otherwise), because their quotes update rarely.
- **Dividend forecasts that peek at the future.** Some ETFs declare a whole year of ex-dates in January while each amount is fixed days before it is paid. `bs.expected_dividends` only uses amounts already paid by the as-of date, adjusts for later splits, and treats a payer as suspended when it has missed more than one and a half payments.

## Thresholds

Index ETFs have tightly packed strikes and very large gamma; single stocks don't. `levels.AssetProfile` holds the thresholds (the near-the-money band, the pin band and floor, the neutral band around the flip), with three defaults: `INDEX`, `HIGH_BETA` and `STOCK`. `levels.profile_for(symbol)` picks one from short built-in lists, which you can replace, or pass your own profile.

## Good to know

- Everything is pure: values in, values out. Nothing reads a clock or a database.
- `bs` uses European pricing. For puts on dividend-free stocks, the implied vol from an American price comes out slightly high when rates are positive, so prefer near-the-money contracts when it matters.
- This is analysis code, not trading advice. Positioning levels are estimates built on an assumption about who holds what.

## Development

```bash
pip install -e ".[test]"
pytest
```

## License

Apache 2.0. If you redistribute this or build on it, keep the [NOTICE](NOTICE) file with it.

## Related

- [polygon-flatfiles](https://github.com/gvdb-dev/polygon-flatfiles): Polygon's options and stock flat files to Parquet
- [gex-mcp](https://github.com/gvdb-dev/gex-mcp): these levels for AI assistants, from your own Polygon key
- [releaselag](https://github.com/gvdb-dev/releaselag): when US macro numbers were really public
- [MarketBell](https://gvdb.dev/apps/marketbell/): a free Mac menu bar app that counts down to each market's open and close

More open source from gvdb: [gvdb.dev/open-source](https://gvdb.dev/open-source/).
