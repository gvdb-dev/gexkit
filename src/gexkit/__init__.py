"""Options gamma exposure (GEX), dealer positioning levels, flow classification and Black-Scholes, as plain functions.

    from gexkit import bs, exposure, levels, flow, occ

Modules:
    occ        parse OCC option symbols; tell standard contracts from adjusted ones (MOD1, SOXS2)
    bs         vectorised Black-Scholes with discrete dividends: price, delta, gamma, implied vol
    exposure   dealer GEX / DEX per contract and per strike, with wall scores
    levels     gamma walls, gamma flip, gamma max pain, pin zones, gamma regime
    flow       OPRA condition codes, NBBO side, tick test, bought / sold labels
"""
__version__ = '0.1.0'
