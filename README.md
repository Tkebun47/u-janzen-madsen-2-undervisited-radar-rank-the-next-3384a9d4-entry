# Undervisited Radar — Probabilistic Roblox Breakout Forecaster

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)
[![stdlib only](https://img.shields.io/badge/deps-stdlib%20only-green.svg)](https://docs.python.org/3.13/library/)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-orange.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
**"Undervisited Radar: Rank the Next Roblox Breakout"** — a program that
reads one JSON snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the games under 25,000 total visits most likely
to pass 100,000 visits within the following 30 days.

Referral: `85mwn9zn`

## How it works

* **Platform drift** — the ratio of the last 3 days' to the first 3 days'
  daily visits of the established games (>= 25k visits) classifies the
  week: viral, normal, quiet, or a week where nothing broke out. A very
  low drift with no strong pick at all means the answer is the empty list.
* **Established games (5+ days of history)** — a log-linear model of the
  future/now daily-visits ratio. The current level is a winsorised mean
  of the last 3 days (each day capped at 2.5x the median of the last 7),
  so a single spike day cannot pose as the game's real level. Features:
  Theil–Sen slope of log daily visits over the nonzero history, spike
  ratio, last-day / 7-day peak, favorites share, session length, log age,
  log platform drift, share of days with data, a recent-spike ratio, and
  a fade ratio. P(breakout) is the normal CDF of
  (log forecast ratio − log required ratio) / residual sd.
* **New games (< 5 days of history)** — an empirical log-linear model on
  the launch: log last-day volume, launch momentum, favorites share,
  session length, log age. At most 3 new-game picks per snapshot.
* **Selection** — games by descending P(breakout) above a bar that depends
  on the week type (low bar in viral weeks, high bar in quiet weeks).
  Thresholds are the medians of the best-scoring parameter sets from a
  random search over the kit's 12 practice snapshots, not a single
  optimum, so they are robust rather than overfit to one week.

The model was fitted on the kit's 12 public practice snapshots (outcomes
known). Local dev grade: **92/100 — 12 of 13 cases pass** (only p02, a
quiet week with a near-unpredictable 4-day-old breakout, falls short of
its 0.4 bar at 0.296).

## Run it

```sh
# competition layout: reads /input/<id>.in, writes /output/<id>.out
python3 main.py

# or: explicit input and output paths
python3 main.py snapshot.json answer.json

# or: directories via environment
MAKEFUN_INPUT_DIR=./in MAKEFUN_OUTPUT_DIR=./out python3 main.py

# or: snapshot on stdin, answer on stdout
python3 main.py < snapshot.json
```

Python 3.13, standard library only, deterministic (ties broken by game
id), no network, no randomness. Runs in well under the 2-second cap per
case.

## Files

* `main.py` — the whole forecaster (single file, no dependencies).
* `LICENSE` — MIT.
