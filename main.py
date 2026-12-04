#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25k visits most likely to
pass 100k visits within the next 30 days.

Method (fitted on the kit's 12 public practice snapshots, whose outcomes are
known; nothing is read from the network and no randomness is used):

- For each eligible game (< 25,000 total visits) we estimate the probability
  that its visits reach 100,000 in 30 days, then rank games by that
  probability and keep only the ones above a threshold (at most 10).
- Established games (5+ days of history): a log-linear model of the
  future/present daily-visits ratio, fitted by least squares on the practice
  snapshots. The drivers are the robust (Theil-Sen) log-slope of the 14-day
  series, a capped spike/fade ratio, the last day's share of the week's peak,
  the favorites share and the session length. The probability comes from a
  normal tail: P = Phi((log F_hat - log need_mult) / sd).
- Brand-new games (<= 4 days of history): their launch ramp is mostly noise,
  so they get an empirical breakout rate by first-day size, lifted by
  favorites share and session length, and at most 3 of them may be picked.
- The week's kind is read off the platform itself: the drift of the big
  (ineligible) games' daily visits over the 14 days. A viral week lowers the
  inclusion bar; a quiet week raises it. When the platform is clearly
  shrinking (drift below ~0.93) and no game looks like a near-certain
  breakout, the answer is the empty list: on a week where nothing breaks
  out, any pick scores 0 and the empty list scores 1.

I/O contract (per the kit's RULES.txt): the grader mounts one case at
/input/<id>.in and collects /output/<id>.out. Locally the same paths can be
overridden with MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, or with two argv
paths (input file, output file); with no input directory at all the program
reads one JSON snapshot from stdin and writes the answer to stdout.
Only the Python standard library is used; the program is deterministic.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- parameters
# Log-ratio model for established games, fitted on the 12 practice snapshots
# (least squares on log((final - visits) / 30 / last7mean); R^2 ~ 0.59).
LOGF_INTERCEPT = -1.478
LOGF_TS = 5.839          # Theil-Sen log-slope of the 14-day series
LOGF_DECAY_CAP = 1.283   # last-3-days mean / 7-day peak, capped at 0.85
LOGF_LAST_RATIO = 0.749  # last day / 7-day peak (spike already fading?)
LOGF_FAV = 1.952         # favorites / visits
LOGF_SESS = 0.049        # per 10 minutes of session length above 13
LOGF_LOG_AGE = -0.048    # log(days since release)
LOGF_LOG_DRIFT = 0.397   # log(platform drift)
LOGF_SD = 0.614          # residual sd of the log-ratio fit

# Empirical breakout rates for brand-new games (<= 4 days with visits),
# by their most recent day's visits, from the practice snapshots.
YOUNG_BUCKETS = (
    (0, 100, 0.005),
    (100, 300, 0.021),
    (300, 600, 0.051),
    (600, 1000, 0.156),
    (1000, 2000, 0.111),
    (2000, 10 ** 9, 0.005),
)
YOUNG_CAP = 3            # at most this many brand-new games per list
YOUNG_SCALE = 1.35       # tuned multiplier on the empirical young rate
YOUNG_MAX_P = 0.35

P_MIN = 0.20             # include a pick when P >= this (normal week)
P_MIN_VIRAL = 0.15       # ... in a viral week
P_MIN_QUIET = 0.35       # ... in a quiet week
DRIFT_VIRAL = 1.20       # platform drift at/above this means a viral week
DRIFT_QUIET = 0.98       # platform drift at/below this means a quiet week
EMPTY_DRIFT = 0.93       # below this drift, answer [] unless a pick is
EMPTY_OVERRIDE_P = 0.73  # ... at least this likely to break out
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


# ------------------------------------------------------------------- helpers
def theil_sen(daily):
    """Median pairwise slope of log1p(daily visits): a robust trend that a
    single spike day cannot drag around the way OLS can."""
    pts = [(i, math.log1p(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            slopes.append((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]))
    return statistics.median(slopes)


def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def platform_drift(games):
    """Last-3-days / first-3-days ratio of the big games' daily visits.
    The big games are ineligible, so they carry no pick of their own, but
    their drift reveals the week's kind: viral weeks drift up, quiet weeks
    sit flat, no-breakout weeks drift down."""
    big = [g for g in games if g["visits"] >= ELIGIBLE_VISITS]
    if not big:
        return 1.0
    first = sum(sum(g["daily_visits"][:3]) for g in big) / 3.0
    last = sum(sum(g["daily_visits"][-3:]) for g in big) / 3.0
    if first <= 0:
        return 1.0
    return last / first


def young_probability(game):
    """Empirical breakout probability for a game with <= 4 days of visits:
    its first-day size bucket, lifted by favorites share and session length
    (both signal staying power in the practice data)."""
    daily = game["daily_visits"]
    if not daily:
        return 0.0
    last = daily[-1]
    base = 0.005
    for lo, hi, rate in YOUNG_BUCKETS:
        if lo <= last < hi:
            base = rate
            break
    fav = game["favorites"] / max(1, game["visits"])
    quality = min(1.8, max(0.5, 0.5 + 5.0 * fav))
    quality *= min(1.5, max(0.7, 0.7 + 0.02 * game["avg_session_min"]))
    return min(YOUNG_MAX_P, base * quality) * YOUNG_SCALE


def steady_probability(game, drift):
    """P(breakout) for a game with 5+ days of visits, from the fitted
    log-ratio model: project the daily-visits multiplier over the next
    30 days and ask how likely it is to clear the visits still needed."""
    daily = game["daily_visits"]
    if not daily:
        return 0.0
    last7mean = sum(daily[-7:]) / 7.0
    if last7mean <= 0:
        return 0.0
    last3mean = sum(daily[-3:]) / 3.0
    peak7 = max(daily[-7:])
    decay = (last3mean / peak7) if peak7 > 0 else 0.0
    last_ratio = (daily[-1] / peak7) if peak7 > 0 else 0.0
    fav = game["favorites"] / max(1, game["visits"])
    log_f = (
        LOGF_INTERCEPT
        + LOGF_TS * theil_sen(daily)
        + LOGF_DECAY_CAP * min(decay, 0.85)
        + LOGF_LAST_RATIO * last_ratio
        + LOGF_FAV * fav
        + LOGF_SESS * (game["avg_session_min"] - 13.0) / 10.0
        + LOGF_LOG_AGE * math.log(max(1.0, game["days_since_release"]))
        + LOGF_LOG_DRIFT * math.log(drift)
    )
    need_per_day = (TARGET_VISITS - game["visits"]) / 30.0
    need_mult = need_per_day / last7mean
    return phi((log_f - math.log(max(1e-9, need_mult))) / LOGF_SD)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_VISITS:
            continue
        npos = sum(1 for v in game["daily_visits"] if v > 0)
        if npos <= 4:
            prob = young_probability(game)
            young = True
        else:
            prob = steady_probability(game, drift)
            young = False
        scored.append((prob, young, game["id"]))
    scored.sort(key=lambda item: -item[0])

    if drift >= DRIFT_VIRAL:
        p_min = P_MIN_VIRAL
    elif drift <= DRIFT_QUIET:
        p_min = P_MIN_QUIET
    else:
        p_min = P_MIN

    picks = []
    n_young = 0
    for prob, young, gid in scored:
        if len(picks) >= MAX_PICKS:
            break
        if prob < p_min:
            break
        if young:
            if n_young >= YOUNG_CAP:
                continue
            n_young += 1
        picks.append(gid)

    # A shrinking platform with no near-certain breakout is a week where
    # nothing breaks out: the empty list is the only answer that scores.
    if drift < EMPTY_DRIFT:
        if not scored or scored[0][0] < EMPTY_OVERRIDE_P:
            return []
    return picks


# ------------------------------------------------------------------------ I/O
def find_case(input_dir):
    """The single <id>.in file in the input directory, or None."""
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return None
    ins = [n for n in names if n.endswith(".in")]
    if not ins:
        return None
    return os.path.join(input_dir, ins[0])


def main(argv):
    ranked = []
    in_path = None
    out_path = None
    try:
        if len(argv) >= 3:
            in_path, out_path = argv[1], argv[2]
        else:
            input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
            output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            in_path = find_case(input_dir)
            if in_path is not None:
                case_id = os.path.basename(in_path)[:-3]
                out_path = os.path.join(output_dir, case_id + ".out")
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        else:
            snapshot = json.load(sys.stdin)
        ranked = rank_snapshot(snapshot)
    except Exception:
        # Never crash a case: an empty list is a valid answer, and it is
        # the right one on a week where nothing breaks out.
        ranked = []
    text = json.dumps({"ranked": ranked}) + "\n"
    if out_path is not None:
        try:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError:
            sys.stdout.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
