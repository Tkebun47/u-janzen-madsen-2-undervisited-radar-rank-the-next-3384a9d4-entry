# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tkebun47/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Tkebun47/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A deterministic Python program that reads one snapshot of Roblox game records and writes a ranked shortlist (at most 10) of the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

## How it works

The forecaster is fitted on the kit's 12 public practice snapshots, whose outcomes are known — no network, no randomness, standard library only:

- **Established games (5+ days of history):** a log-linear model of the future/present daily-visits ratio. Its drivers are the robust Theil–Sen log-slope of the 14-day series, a capped spike/fade ratio (last-3-days mean vs the week's peak), the last day's share of the peak (a spike already fading is penalised), the favorites share, and the session length. The breakout probability is a normal tail: P = Φ((log F̂ − log need) / σ), where *need* is the daily-visits multiple still required to reach 100,000.
- **Brand-new games (≤ 4 days of history):** their launch ramp is mostly noise, so they get an empirical breakout rate by first-day size, lifted by favorites share and session length — and at most 3 of them may be picked.
- **The week's kind is read off the platform itself:** the drift of the big (ineligible) games' daily visits over the 14 days. A viral week lowers the inclusion bar; a quiet week raises it. When the platform is clearly shrinking and no game looks like a near-certain breakout, the answer is the **empty list** — on a week where nothing breaks out, any pick scores 0 and the empty list scores 1.

## Results on the public examples

| case | kind | score | bar | result |
| ---- | ---- | ----: | --: | ------ |
| ex1 | example | 1.000 | 1.0 | pass |
| p01–p03 | quiet | 0.613 / 0.296 / 0.765 | 0.4 | 2 pass |
| p04–p06 | normal | 0.553 / 0.805 / 0.431 | 0.4 | 3 pass |
| p07–p09 | viral | 0.519 / 0.703 / 0.602 | 0.4 | 3 pass |
| p10–p12 | no breakout | 1.000 / 1.000 / 1.000 | 0.4 | 3 pass (empty list) |

12 of 13 public examples pass (total score 9.287 of 13). Each case runs in ~0.05 s, far inside the 2 s cap, and two runs are byte-identical.

## How to run

The grader mounts one case at `/input/<id>.in` and collects `/output/<id>.out`:

```sh
python3 main.py
```

Locally the same paths can be overridden with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`, or with two argv paths (input file, output file); with no input directory at all it reads one JSON snapshot from stdin and writes the answer to stdout:

```sh
mkdir -p in out && cp <case>.in in/
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 main.py
python3 main.py < snapshot.json
```

## Entry

- Competition: [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
- Entry by [@tukang-kebun](https://make.fun/r/85mwn9zn) — [make.fun referral](https://make.fun/r/85mwn9zn)
