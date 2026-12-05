#!/usr/bin/env python3
"""Undervisited Radar v2: rank small games likely to break out past 100k visits.

Two log-linear models (mature / young, split by days with nonzero visits)
predict the log ratio of future to current daily visits from 26 features;
a normal CDF turns that into a breakout probability.  A week-level gate
(median trend of established games) sets the probability bar, or vetoes
the week entirely.  Coefficients come from a ridge fit (lambda=3) on the
12 public practice snapshots, validated leave-one-snapshot-out.
"""
import json
import math
import os
import statistics
import sys

# (intercept, residual sd, coefficients) per model
MATURE = (-3.376637, 0.523118, [
    -0.596676, 0.151986, 9.524205, -0.69954, -5.080513, 0.112423,
    0.061843, -0.899275, -0.471305, -0.178446, -0.152869, 3.358949,
    0.011137, -0.065286, 0.137158, 0.0, 0.24606, 0.120945, 0.109612,
    0.031258, 0.719555, 0.298089, 0.584838, -0.090971, 0.410532, -0.009759])
YOUNG = (-2.866147, 0.818754, [
    -0.041566, -0.112579, -1.46923, -0.085467, 1.75408, -0.061662,
    -0.052034, 0.50521, -0.059504, 0.0, -0.886421, 8.576131, 0.043782,
    -0.042703, 1.799251, 0.0, 1.173026, 0.480958, 3.842831, -0.035996,
    0.974132, 0.533452, 0.507002, -0.258945, 0.092634, -1.508402])


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def daily(game):
    """The 14 daily counts, zero-padded on the left if short or missing."""
    d = list(game.get("daily_visits") or [])
    return ([0] * 14 + d)[-14:]


def suffix(d):
    """Daily visits from the first nonzero day onward."""
    for i, v in enumerate(d):
        if v > 0:
            return d[i:]
    return list(d)


def ts_slope(series):
    """Theil-Sen slope of log(v+1): median of all pairwise slopes."""
    y = [math.log(v + 1) for v in series]
    slopes = [(y[j] - y[i]) / (j - i)
              for i in range(len(y)) for j in range(i + 1, len(y))]
    return statistics.median(slopes) if slopes else 0.0


def ols_slope(series):
    """Least-squares slope of log(v+1) against the day index."""
    n = len(series)
    if n < 2:
        return 0.0
    y = [math.log(v + 1) for v in series]
    mx, my = (n - 1) / 2, mean(y)
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y[i] - my) for i in range(n)) / den if den else 0.0


def features(game, drift):
    d = daily(game)
    visits = game.get("visits", 0)
    med7 = statistics.median(d[-7:])
    cap = 2.5 * med7 if med7 > 0 else math.inf
    now = mean([min(v, cap) for v in d[-3:]])
    need = max((100000 - visits) / 30, 1)
    m1, m3, m7 = d[-1], mean(d[-3:]), mean(d[-7:])
    prev4, first7 = mean(d[-7:-3]), mean(d[:7])
    peak, peak7 = max(d), max(d[-7:])
    fav = game.get("favorites", 0) / visits if visits else 0.0
    sess = game.get("avg_session_min", 0)
    age = game.get("days_since_release", 0)
    sd7 = statistics.pstdev(d[-7:])
    ups = sum(1 for i in range(1, 14) if d[i] > d[i - 1]) / 13
    last3max = max(d[-3:])
    med_earlier = statistics.median(d[:-3])
    suf = suffix(d)
    ts = ts_slope(suf)
    nnz = sum(1 for v in d if v > 0)
    log_drift = math.log(max(drift, 1e-9))
    return [
        math.log((now + 1) / (need + 1)),
        math.log((m7 + 1) / (need + 1)),
        ts,
        ols_slope(d[-7:]),
        ols_slope(suf),
        math.log((m3 + 1) / (prev4 + 1)),
        math.log((m7 + 1) / (first7 + 1)),
        math.log(max(min(peak / max(now, 1), 5), 1e-9)),
        d[-1] / peak7 if peak7 else 0.0,
        math.log(max(min(last3max / max(med_earlier, 1), 20), 1e-9)),
        d[-1] / last3max if last3max else 0.0,
        fav,
        sess,
        math.log(max(age, 1)),
        nnz / 14,
        1.0 if nnz < 5 else 0.0,
        log_drift,
        sd7 / (m7 + 1),
        ups,
        math.log(visits + 1),
        math.log((m1 + 1) / (m7 + 1)),
        min(d[-3:]) / (m3 + 1),
        ts * log_drift * 10,
        fav * sess,
        math.log(max([v for v in d if v > 0], default=0) + 1),
        (13 - d.index(peak)) / 14,
    ]


def breakout_prob(game, drift):
    feats = features(game, drift)
    nnz = sum(1 for v in daily(game) if v > 0)
    intercept, sd, coef = YOUNG if nnz < 5 else MATURE
    log_ratio = intercept + sum(c * f for c, f in zip(coef, feats))
    z = (log_ratio + feats[0]) / sd
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def solve(data):
    games = data.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    if len(eligible) == 1:
        return [eligible[0]["id"]]
    established = [g for g in games if g.get("visits", 0) >= 25000]
    slope = (statistics.median([ts_slope(suffix(daily(g)))
                                 for g in established])
             if established else 0.0)
    if slope < -0.017:
        return []
    bar = 0.06 if slope >= 0.015 else 0.32 if slope < 0 else 0.12
    first = sum(sum(daily(g)[:3]) for g in established)
    last = sum(sum(daily(g)[-3:]) for g in established)
    drift = last / first if first else 1.0
    scored = sorted(((breakout_prob(g, drift), g["id"]) for g in eligible),
                    key=lambda t: (-t[0], t[1]))
    return [gid for p, gid in scored if p >= bar][:10]


def run_text(text):
    data = json.loads(text) if text.strip() else {}
    return json.dumps({"ranked": solve(data)}, separators=(",", ":")) + "\n"


def main(argv):
    if len(argv) >= 3:
        with open(argv[1], encoding="utf-8") as fh:
            out = run_text(fh.read())
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(out)
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or (
        "/input" if os.path.isdir("/input") else None)
    if in_dir and os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
            os.makedirs(out_dir, exist_ok=True)
            for name in names:
                with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                    out = run_text(fh.read())
                with open(os.path.join(out_dir, name[:-3] + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write(out)
            return
    sys.stdout.write(run_text(sys.stdin.read()))


if __name__ == "__main__":
    main(sys.argv)
