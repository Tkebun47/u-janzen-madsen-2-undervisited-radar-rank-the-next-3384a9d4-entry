#!/usr/bin/env python3
"""Undervisited Radar — probabilistic Roblox breakout forecaster.

Reads one JSON snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the eligible games (< 25,000 total visits) most
likely to pass 100,000 visits within the following 30 days.

Method (fitted by me on the kit's 12 public practice snapshots, whose
30-day outcomes are known):

* Platform drift: the ratio of the last 3 days' daily visits to the first
  3 days' for the established games (>= 25k visits). It tells which kind
  of week this is — viral, normal, quiet, or a week where nothing broke
  out (drift below ~0.92 with no strong pick means: output nothing).
* Established games (5+ days of nonzero history): a log-linear model of
  the future/now daily-visits ratio. The current level is a winsorised
  mean of the last 3 days (each day capped at 2.5x the median of the last
  7, so a single spike day cannot masquerade as the game's real level).
  Features: Theil-Sen slope of log daily visits over the nonzero history,
  spike ratio, last-day / 7-day peak, favorites share, session length,
  log age, log platform drift, share of days with data, a recent-spike
  ratio (last-3-days max vs the earlier median — spikes that just fired
  fade fast), and a fade ratio (last day / last-3-days max).
  P(breakout) is the normal CDF of (log forecast ratio - log required
  ratio) / residual sd.
* New games (fewer than 5 days of history): an empirical log-linear model
  on the launch: log last-day volume, launch momentum (last vs first
  nonzero day), favorites share, session length and log age. At most 3
  new-game picks per snapshot.
* Selection: take games by descending P(breakout) above a bar that
  depends on the week type (viral weeks get a low bar, quiet weeks a
  high one). Bars are the medians of the best-scoring parameter sets
  from a random search over the practice snapshots, not a single optimum,
  so they are robust rather than overfit to one week.

Python 3.13, standard library only, deterministic (ties broken by game
id), no network, no randomness.

I/O contract (per the competition rules): for each test the snapshot is
at /input/<id>.in and the answer goes to /output/<id>.out. This program
also accepts two argv paths (input, output), the MAKEFUN_INPUT_DIR /
MAKEFUN_OUTPUT_DIR environment variables, and a stdin -> stdout
fallback, so it can be exercised locally on a single file.
"""

import json
import math
import os
import statistics
import sys

# --- fitted constants (my own least-squares fit on the 12 practice snapshots) ---
# Mature-game log-linear model, features in order:
#   [1, suffix slope, log spike, last/peak7, fav share, session min,
#    log age, log drift, nonzero-days/14, log recent-spike, fade]
MATURE_COEF = [-0.983424, 4.746669, -0.398741, 0.490643, 1.98404, 0.005492,
               -0.063167, 0.403211, 0.452774, -0.077006, 0.475033]
MATURE_SD = 0.575415
# New-game log-linear model, features in order:
#   [1, log(last+1), log momentum, fav share, session min, log age]
YOUNG_COEF = [0.846487, -0.204043, 0.93709, 4.257178, 0.023629, -0.212223]
YOUNG_SD = 0.89872

# Selection thresholds: medians of the top-scoring random-search sets.
BAR_VIRAL = 0.079326    # drift >= 1.20
BAR_NORMAL = 0.220482   # 0.98 < drift < 1.20
BAR_QUIET = 0.366352    # drift <= 0.98
YOUNG_MAX = 3         # at most 3 new-game picks
EMPTY_DRIFT = 0.919798  # below this drift ...
STRONG_P = 0.679556     # ... with no pick this strong, the week had no breakout
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
HORIZON_DAYS = 30


def normal_cdf(z):
    """Standard normal CDF, via erf (stdlib only)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def theil_sen_suffix(daily):
    """Median pairwise slope of log(daily+1), over the nonzero suffix only.

    Starting the slope at the first nonzero day keeps a launch ramp
    (zeros -> first days) from inflating the slope of a game that is
    actually flat or fading since launch.
    """
    first = None
    for i, v in enumerate(daily):
        if v > 0:
            first = i
            break
    if first is None:
        return 0.0
    vals = daily[first:]
    if len(vals) < 2:
        return 0.0
    pts = [(i, math.log(v + 1)) for i, v in enumerate(vals)]
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            slopes.append((pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0]))
    return statistics.median(slopes) if slopes else 0.0


def winsor_now(daily):
    """Robust current daily level: mean of the last 3 days, each capped
    at 2.5x the median of the last 7 days, so one spike day cannot
    inflate the level a game is judged at."""
    if not daily:
        return 0.0
    med7 = statistics.median(daily[-7:])
    cap = 2.5 * med7 if med7 > 0 else float("inf")
    last3 = daily[-3:]
    return sum(min(v, cap) for v in last3) / len(last3)


def platform_drift(games):
    """Last-3-days / first-3-days daily visits of established games."""
    first = 0
    last = 0
    for g in games:
        if g.get("visits", 0) >= ELIGIBLE_VISITS:
            d = g.get("daily_visits") or []
            if d:
                first += sum(d[:3])
                last += sum(d[-3:])
    if first <= 0:
        return 1.0
    return last / first


def fav_share(game):
    visits = game.get("visits") or 0
    if visits <= 0:
        return 0.0
    return (game.get("favorites") or 0) / visits


def mature_features(game, drift):
    """Feature vector + robust current level for an established game."""
    daily = game.get("daily_visits") or []
    now = winsor_now(daily)
    nz = sum(1 for v in daily if v > 0)
    peak = max(daily) if daily else 0
    spike = min(peak / now, 3.0) if now > 0 else 1.0
    peak7 = max(daily[-7:]) if daily else 0
    last_peak = (daily[-1] / peak7) if peak7 > 0 else 0.0
    earlier = daily[:-3]
    med_earlier = statistics.median(earlier) if earlier else 1.0
    recent_spike = min(max(daily[-3:]) / max(med_earlier, 1.0), 20.0) if daily else 1.0
    fade = (daily[-1] / max(daily[-3:])) if daily and max(daily[-3:]) > 0 else 0.0
    feats = [
        1.0,
        theil_sen_suffix(daily),
        math.log(spike),
        last_peak,
        fav_share(game),
        game.get("avg_session_min") or 0.0,
        math.log(max(game.get("days_since_release") or 1, 1)),
        math.log(drift),
        nz / 14.0,
        math.log(recent_spike),
        fade,
    ]
    return feats, now


def young_features(game):
    """Feature vector for a new game (fewer than 5 days of history)."""
    daily = game.get("daily_visits") or []
    nonzero = [v for v in daily if v > 0]
    last = daily[-1] if daily else 0
    first = nonzero[0] if nonzero else 0
    momentum = math.log((last + 1) / (first + 1)) if first > 0 else 0.0
    return [
        1.0,
        math.log(last + 1),
        momentum,
        fav_share(game),
        game.get("avg_session_min") or 0.0,
        math.log(max(game.get("days_since_release") or 1, 1)),
    ]


def breakout_probability(game, drift):
    """P(game passes 100k visits in the next 30 days)."""
    daily = game.get("daily_visits") or []
    nz = sum(1 for v in daily if v > 0)
    visits = game.get("visits") or 0
    if nz >= 5:
        feats, now = mature_features(game, drift)
        if now <= 0:
            return 0.0
        log_ratio = sum(c * x for c, x in zip(MATURE_COEF, feats))
        need = (BREAKOUT_VISITS - visits) / HORIZON_DAYS / now
        if need <= 0:
            return 1.0
        return normal_cdf((log_ratio - math.log(need)) / MATURE_SD)
    last = daily[-1] if daily else 0
    if last <= 0:
        return 0.0
    feats = young_features(game)
    log_ratio = sum(c * x for c, x in zip(YOUNG_COEF, feats))
    need = (BREAKOUT_VISITS - visits) / HORIZON_DAYS / last
    if need <= 0:
        return 1.0
    return normal_cdf((log_ratio - math.log(need)) / YOUNG_SD)


def rank_games(snapshot):
    """Ranked list of eligible game ids, likeliest breakout first."""
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    if drift >= 1.20:
        bar = BAR_VIRAL
    elif drift <= 0.98:
        bar = BAR_QUIET
    else:
        bar = BAR_NORMAL

    scored = []
    for game in games:
        if (game.get("visits") or 0) >= ELIGIBLE_VISITS:
            continue
        daily = game.get("daily_visits") or []
        is_young = sum(1 for v in daily if v > 0) < 5
        scored.append((breakout_probability(game, drift), game.get("id"), is_young))
    # Deterministic order: probability desc, then game id.
    scored.sort(key=lambda t: (-t[0], t[1] or ""))

    eligible = [g for g in games if (g.get("visits") or 0) < ELIGIBLE_VISITS]
    if len(eligible) == 1 and scored:
        return [scored[0][1]]

    # A week where nothing broke out is slower and weaker still: with a
    # very low drift and no strong pick at all, any pick scores 0, so
    # the right answer is the empty list.
    if drift < EMPTY_DRIFT and (not scored or scored[0][0] < STRONG_P):
        return []

    picks = []
    young_picks = 0
    for prob, gid, is_young in scored:
        if len(picks) >= MAX_PICKS:
            break
        if is_young:
            if young_picks >= YOUNG_MAX:
                continue
            young_picks += 1
        if prob < bar:
            continue
        picks.append(gid)
    return picks


def solve_snapshot(snapshot):
    return {"ranked": rank_games(snapshot)}


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    answer = solve_snapshot(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
        fh.write("\n")


def main(argv):
    # 1. Two argv paths: input snapshot, output answer.
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    # 2. Environment directories (local runs / grade-local driver).
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if in_dir and out_dir:
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                process_file(os.path.join(in_dir, name),
                             os.path.join(out_dir, name[:-3] + ".out"))
        return 0
    # 3. The competition layout: /input/<id>.in -> /output/<id>.out.
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
        if names:
            os.makedirs("/output", exist_ok=True)
            for name in names:
                process_file(os.path.join("/input", name),
                             os.path.join("/output", name[:-3] + ".out"))
            return 0
    # 4. Fallback: snapshot on stdin, answer on stdout.
    snapshot = json.load(sys.stdin)
    json.dump(solve_snapshot(snapshot), sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
