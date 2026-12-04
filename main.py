#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot (JSON: snapshot_date + games with 14 daily visit counts)
from /input/<id>.in and writes {"ranked": [...]} to /output/<id>.out.

Model, in one paragraph: for each eligible game (total visits under 25,000)
fit a robust log-linear trend (Theil-Sen) to its daily visits since release,
shrink the slope toward zero when only a few days of history exist, and
measure acceleration (recent-half slope minus early-half slope) alongside
momentum. The next 30 days are projected from the fitted level at a damped,
capped growth rate, and the game is scored by how far that projection plus
its current visits pass 100,000, adjusted by engagement (favorites share,
session length), consistency of growth, and penalties for spikes: a faded
spike whose peak is behind it and still decaying, and any single-day jump
of 4x or more from a meaningful base (in the practice data, no game with
such a jump ever broke out, 0 of 239). The score maps to a probability
with a sigmoid; only games above a threshold are listed. The ORDER inside
the list also uses snapshot context: each game's percentile of momentum
and of engagement within this snapshot, so the ranking adapts to quiet
versus viral weeks instead of relying on absolute thresholds alone — while
the inclusion gate stays absolute, so a dead week still yields an empty
list. List length adapts to the week's platform drift (median weekly
growth across the snapshot): viral weeks get up to 10 picks, normal weeks
6, quiet weeks 4, and a week that looks dead gets at most 3 picks at a
near-certainty threshold.

Stdlib only. No network, no randomness, no wall-clock use: identical input
gives identical output bytes. Never crashes: every parse is guarded and the
program always exits 0, writing an empty list on total failure.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
HORIZON_DAYS = 30
MAX_PICKS = 10

# Tuned constants (fitted on the 12 public practice snapshots, then checked
# on a fixed synthetic set of 9 generated weeks; see README).
DAMP = 0.8            # growth-rate damping: viral growth fades
CAP = 0.15            # cap on the projected daily growth rate
SHRINK_K = 6.0        # evidence shrinkage: slope *= nz / (nz + SHRINK_K)
SCALE = 30000.0       # sigmoid scale on the projected-visit gap
THRESHOLD = 0.4       # include a game only above this probability
THRESHOLD_DEAD = 0.95  # ...and this high when the week looks dead
JUMP_RATIO = 4.0      # a single-day jump this big never sustains
JUMP_PENALTY = 3.0    # log-odds penalty for such a jump
RECENT_DECLINE = -0.2  # recent 3-day slope below this pulls the trend down
RECENT_WEIGHT = 0.5
ACCEL_WEIGHT = 1.0    # log-odds weight on acceleration (bounded to +/-1)
DECAY_WEIGHT = 1.0    # log-odds weight on post-peak decay, log(last/peak)
PCT_MOMENTUM = 1.5    # snapshot-percentile weight on momentum (order only)
PCT_ENGAGEMENT = 1.5  # snapshot-percentile weight on engagement (order only)


def _num(value, default=0.0):
    """Coerce a JSON value to a float, or default when it is not a number."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _int(value, default=0):
    return int(_num(value, float(default)))


def _theil_sen(values):
    """Median pairwise slope and median intercept of a log series.

    Returns (slope, intercept). With fewer than two points the slope is 0
    and the intercept is the single value (or 0 when there is none).
    """
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, values[0]
    slopes = []
    for i in range(n):
        vi = values[i]
        for j in range(i + 1, n):
            slopes.append((values[j] - vi) / (j - i))
    slope = statistics.median(slopes)
    intercept = statistics.median([values[i] - slope * i for i in range(n)])
    return slope, intercept


def _percentile(values, value):
    """Mid-rank percentile of value inside values (0..1), deterministic."""
    n = len(values)
    if n <= 1:
        return 0.5
    below = sum(1 for x in values if x < value)
    equal = sum(1 for x in values if x == value)
    return (below + 0.5 * equal) / (n - 1)


def _game_features(game):
    """Extract the per-game numbers the model needs, defensively."""
    daily = game.get("daily_visits") or []
    days = []
    for raw in daily:
        v = _int(raw, 0)
        days.append(v if v > 0 else 0)
    age = _int(game.get("days_since_release"), 0)
    if age <= 0:
        age = len(days) if days else 14
    # Only the days since release carry signal; earlier days are pre-release
    # zeros. A game older than the window keeps all 14 days.
    keep = min(len(days), age) if age < len(days) else len(days)
    window = days[-keep:] if keep < len(days) else days
    visits = _int(game.get("visits"), 0)
    if visits <= 0:
        visits = sum(days)
    favorites = _int(game.get("favorites"), 0)
    fav_share = (favorites / visits) if visits > 0 else 0.0
    if fav_share < 0.0:
        fav_share = 0.0
    if fav_share > 1.0:
        fav_share = 1.0
    session = _num(game.get("avg_session_min"), 0.0)
    if session < 0.0:
        session = 0.0

    nonzero = sum(1 for x in window if x > 0)
    log_days = [math.log(x + 1.0) for x in window]
    slope, intercept = _theil_sen(log_days)
    level = math.exp(max(intercept + slope * (len(window) - 1), 0.0)) - 1.0
    if level < 0.0:
        level = 0.0

    # Acceleration: recent-half slope minus early-half slope of the window.
    # A game still speeding up is worth more than one coasting at the same
    # average slope; a game slowing down is worth less.
    half = len(log_days) // 2
    if half >= 2 and len(log_days) - half >= 2:
        early_slope, _ = _theil_sen(log_days[:half])
        late_slope, _ = _theil_sen(log_days[half:])
        accel = late_slope - early_slope
    else:
        accel = 0.0

    # Recent 3-day trend: a sharp recent decline is a warning even when the
    # whole-window trend still points up (a spike fading, not growth).
    recent_slope, _ = _theil_sen(log_days[-3:])

    # Biggest single-day jump inside the window, counting only jumps from a
    # meaningful base (a jump from a near-zero day is launch noise, and a
    # jump from zero is not a ratio at all).
    biggest_jump = 0.0
    for prev, cur in zip(window, window[1:]):
        if prev >= 20 and cur > 0:
            ratio = cur / prev
            if ratio > biggest_jump:
                biggest_jump = ratio

    # Consistency: share of rising days and volatility of daily log growth.
    ratios = [b - a for a, b in zip(log_days, log_days[1:])]
    if ratios:
        up_share = sum(1 for r in ratios if r > 0.02) / len(ratios)
        volatility = statistics.pstdev(ratios) if len(ratios) > 1 else 0.0
    else:
        up_share = 0.5
        volatility = 0.0

    # Spike-then-decay: the peak day is behind the game and the latest day
    # is well below it, so the recent level is inflated by a dying spike.
    # The ratio is 1.0 when the peak is the latest day (no decay at all).
    decay_ratio = 1.0
    if window:
        peak = max(window)
        peak_from_end = len(window) - 1 - window[::-1].index(peak)
        if peak > 0 and peak_from_end >= 1:
            decay_ratio = window[-1] / peak

    return {
        "visits": visits,
        "fav_share": fav_share,
        "session": session,
        "age": age,
        "nonzero": nonzero,
        "slope": slope,
        "accel": accel,
        "recent_slope": recent_slope,
        "level": level,
        "biggest_jump": biggest_jump,
        "up_share": up_share,
        "volatility": volatility,
        "decay_ratio": decay_ratio,
    }


def _log_odds(feat):
    """Log-odds that one game breaks out, from its features alone."""
    # Evidence shrinkage: a slope read off two or three days is mostly
    # noise, so pull it toward zero. A recent sharp decline pulls it down
    # further, but a recent rise never pushes it up (that way lies chasing
    # spikes).
    slope = feat["slope"]
    if feat["recent_slope"] < RECENT_DECLINE:
        slope += RECENT_WEIGHT * (feat["recent_slope"] - RECENT_DECLINE)
    evidence = feat["nonzero"] / (feat["nonzero"] + SHRINK_K)
    slope *= evidence

    # Damped, capped growth rate: fewer observed days also cap how fast the
    # game is allowed to keep growing in the projection.
    cap = CAP
    young_cap = 0.04 + 0.012 * feat["nonzero"]
    if young_cap < cap:
        cap = young_cap
    rate = slope * DAMP
    if rate > cap:
        rate = cap
    if rate < -0.03:
        rate = -0.03

    # Project the next 30 days from the fitted level at that rate.
    future = 0.0
    level = feat["level"]
    for _ in range(HORIZON_DAYS):
        level *= 1.0 + rate
        future += level
    gap = future + feat["visits"] - BREAKOUT_VISITS

    # Log-odds from the gap, then bounded adjustments. Engagement and
    # consistency move the odds; they never rescue a game whose projection
    # is far short, and never sink one whose projection is far ahead.
    odds = gap / SCALE
    odds += max(-1.0, min(1.0, 0.5 * (feat["fav_share"] - 0.05) * 10.0))
    odds += max(-1.0, min(1.0, 0.3 * (feat["session"] - 13.0) / 5.0))
    odds += max(-0.5, min(0.5, 0.5 * (feat["up_share"] - 0.4)))
    odds -= min(1.0, 0.5 * feat["volatility"])
    if feat["age"] > 60:
        odds -= 1.0
    odds += ACCEL_WEIGHT * max(-1.0, min(1.0, feat["accel"] * 5.0))
    if feat["decay_ratio"] < 1.0:
        odds += DECAY_WEIGHT * math.log(max(feat["decay_ratio"], 0.05))
    if feat["biggest_jump"] >= JUMP_RATIO:
        odds -= JUMP_PENALTY

    if odds > 30.0:
        odds = 30.0
    if odds < -30.0:
        odds = -30.0
    return odds, slope * evidence


def _probability(log_odds):
    return 1.0 / (1.0 + math.exp(-log_odds))


def _platform_drift(games):
    """Median weekly log-growth across the whole snapshot.

    Tells the week apart without any label: viral weeks drift up across the
    platform (established games included), quiet weeks drift down, and
    weeks where nothing breaks out drift down hardest.
    """
    moves = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 14:
            continue
        first = sum(daily[:7])
        last = sum(daily[-7:])
        if first > 0 and last > 0:
            moves.append(math.log(last / first))
    if not moves:
        return 0.0
    return statistics.median(moves)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot object."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = _platform_drift(games)
    if drift < -0.08:
        limit, threshold = 3, THRESHOLD_DEAD
    elif drift < 0.0:
        limit, threshold = 4, THRESHOLD
    elif drift < 0.12:
        limit, threshold = 6, THRESHOLD
    else:
        limit, threshold = MAX_PICKS, THRESHOLD

    # First pass: features for every eligible game.
    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str) or not game_id:
            continue
        visits = _int(game.get("visits"), 0)
        if visits <= 0:
            visits = sum(_int(x, 0) for x in (game.get("daily_visits") or []))
        if visits >= ELIGIBLE_VISITS:
            continue
        feat = _game_features(game)
        odds, shrunken_slope = _log_odds(feat)
        scored.append([_probability(odds), odds, shrunken_slope, feat, game_id])

    # Snapshot context: percentile of momentum and of engagement within
    # this snapshot. It only reorders the shortlist — the probability gate
    # above stays absolute, so a dead week still yields an empty list.
    slopes = [item[2] for item in scored]
    favs = [item[3]["fav_share"] for item in scored]
    sessions = [item[3]["session"] for item in scored]
    for item in scored:
        pct_momentum = _percentile(slopes, item[2])
        pct_engagement = 0.5 * (
            _percentile(favs, item[3]["fav_share"])
            + _percentile(sessions, item[3]["session"])
        )
        item.append(
            item[1]
            + PCT_MOMENTUM * (pct_momentum - 0.5) * 2.0
            + PCT_ENGAGEMENT * (pct_engagement - 0.5) * 2.0
        )

    # Best first by the context-adjusted order; exact ties break by game id
    # so the order is deterministic.
    scored.sort(key=lambda item: (-item[5], item[4]))
    picks = [game_id for prob, _, _, _, game_id, _ in scored if prob >= threshold]
    return picks[:limit]


def _find_input(argv):
    """Locate the snapshot file: explicit argv path, else the input dir."""
    if len(argv) > 1:
        return argv[1], (argv[2] if len(argv) > 2 else None)
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
    except OSError:
        names = []
    if not names:
        return None, None
    return os.path.join(input_dir, names[0]), None


def _write_output(path, ranked):
    text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


def main(argv):
    input_path, explicit_out = _find_input(argv)
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ranked = []
    stem = "answer"
    try:
        if input_path is not None:
            stem = os.path.splitext(os.path.basename(input_path))[0]
            with open(input_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    if explicit_out:
        out_path = explicit_out
    else:
        out_path = os.path.join(output_dir, stem + ".out")
    try:
        _write_output(out_path, ranked)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
