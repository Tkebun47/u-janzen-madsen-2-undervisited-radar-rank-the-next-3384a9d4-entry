# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://img.shields.io/badge/make.fun-entry-111111)](https://make.fun)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Picks the small games (under 25,000 visits) most likely to pass 100,000
visits within 30 days of a snapshot, or picks none in a quiet week.

## How it works (v2)

Two log-linear models predict the log ratio of future to current daily
visits from 26 features of the 14-day daily series (level vs. the pace
needed to reach 100k, Theil–Sen and least-squares log trends, recent vs.
earlier means, peak ratios, favorites rate, session length, age, up-day
share, and the established games' overall drift). One model covers
mature games (5+ nonzero days), the other young ones. A normal CDF over
the prediction and its residual spread gives each eligible game a
breakout probability. Coefficients are a ridge fit (λ=3) on the 12
public practice snapshots, validated leave-one-snapshot-out.

Selection is gated by the week itself: the median trend slope of
established games (25k+ visits) vetoes the week below −0.017 (empty
list) and otherwise sets the probability bar — 0.06 in a viral week,
0.12 normally, 0.32 in a quiet one. Eligible games at or above the bar
are ranked by probability, at most 10.

## I/O

Reads `/input/<id>.in`, writes `/output/<id>.out` as
`{"ranked": ["<id>", ...]}`. Also accepts two path arguments
(`main.py in out`), `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, or
stdin → stdout. Python standard library only, deterministic.
