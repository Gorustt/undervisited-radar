#!/usr/bin/env python3
"""Undervisited Radar: rank games likeliest to pass 100k visits in 30 days.
Theil-Sen trend + projection vs 100k, spike/engagement/consistency terms,
snap-percentile reorder, deep-quiet (+2.0 for 10+ days of history
when drift < -0.04). Stdlib only, deterministic, always exits 0."""
import json
import math
import os
import statistics
import sys
ELIG = 25000
BRK = 100000
HOR = 30
MAXP = 10
DAMP = 0.8
CAP = 0.15
SHR = 6.0
SCL = 30000.0
THR = 0.4
THRD = 0.95
JRAT = 4.0
JPEN = 3.0
RDEC = -0.2
RWGT = 0.5
AWGT = 1.0
DWGT = 1.0
PMOM = 1.5
PENG = 1.5
def _n(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out
def _int(value, default=0):
    return int(_n(value, float(default)))
def _ts(vs):
    n = len(vs)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, vs[0]
    slopes = []
    for i in range(n):
        vi = vs[i]
        for j in range(i + 1, n):
            slopes.append((vs[j] - vi) / (j - i))
    sp = statistics.median(slopes)
    ic = statistics.median([vs[i] - sp * i for i in range(n)])
    return sp, ic
def _pct(vs, value):
    n = len(vs)
    if n <= 1:
        return 0.5
    below = sum(1 for x in vs if x < value)
    equal = sum(1 for x in vs if x == value)
    return (below + 0.5 * equal) / (n - 1)
def _feat(game):
    daily = game.get("daily_visits") or []
    days = []
    for raw in daily:
        v = _int(raw, 0)
        days.append(v if v > 0 else 0)
    ag = _int(game.get("days_since_release"), 0)
    if ag <= 0:
        ag = len(days) if days else 14
    keep = min(len(days), ag) if ag < len(days) else len(days)
    win = days[-keep:] if keep < len(days) else days
    visits = _int(game.get("visits"), 0)
    if visits <= 0:
        visits = sum(days)
    favorites = _int(game.get("favorites"), 0)
    fv = (favorites / visits) if visits > 0 else 0.0
    if fv < 0.0:
        fv = 0.0
    if fv > 1.0:
        fv = 1.0
    ss = _n(game.get("avg_session_min"), 0.0)
    if ss < 0.0:
        ss = 0.0
    nz = sum(1 for x in win if x > 0)
    ld = [math.log(x + 1.0) for x in win]
    sp, ic = _ts(ld)
    lv = math.exp(max(ic + sp * (len(win) - 1), 0.0)) - 1.0
    if lv < 0.0:
        lv = 0.0
    half = len(ld) // 2
    if half >= 2 and len(ld) - half >= 2:
        early_slope, _ = _ts(ld[:half])
        late_slope, _ = _ts(ld[half:])
        ac = late_slope - early_slope
    else:
        ac = 0.0
    rs, _ = _ts(ld[-3:])
    bj = 0.0
    for prev, cur in zip(win, win[1:]):
        if prev >= 20 and cur > 0:
            ratio = cur / prev
            if ratio > bj:
                bj = ratio
    rt = [b - a for a, b in zip(ld, ld[1:])]
    if rt:
        up = sum(1 for r in rt if r > 0.02) / len(rt)
        vol = statistics.pstdev(rt) if len(rt) > 1 else 0.0
    else:
        up = 0.5
        vol = 0.0
    dr = 1.0
    if win:
        peak = max(win)
        peak_from_end = len(win) - 1 - win[::-1].index(peak)
        if peak > 0 and peak_from_end >= 1:
            dr = win[-1] / peak
    return {
        "visits": visits,
        "fv": fv,
        "ss": ss,
        "ag": ag,
        "nz": nz,
        "sp": sp,
        "ac": ac,
        "rs": rs,
        "lv": lv,
        "bj": bj,
        "up": up,
        "vol": vol,
        "dr": dr,
    }
def _odds(feat):
    sp = feat["sp"]
    if feat["rs"] < RDEC:
        sp += RWGT * (feat["rs"] - RDEC)
    evidence = feat["nz"] / (feat["nz"] + SHR)
    sp *= evidence
    cap = CAP
    young_cap = 0.04 + 0.012 * feat["nz"]
    if young_cap < cap:
        cap = young_cap
    rate = sp * DAMP
    if rate > cap:
        rate = cap
    if rate < -0.03:
        rate = -0.03
    future = 0.0
    lv = feat["lv"]
    for _ in range(HOR):
        lv *= 1.0 + rate
        future += lv
    gap = future + feat["visits"] - BRK
    odds = gap / SCL
    odds += max(-1.0, min(1.0, 0.5 * (feat["fv"] - 0.05) * 10.0))
    odds += max(-1.0, min(1.0, 0.3 * (feat["ss"] - 13.0) / 5.0))
    odds += max(-0.5, min(0.5, 0.5 * (feat["up"] - 0.4)))
    odds -= min(1.0, 0.5 * feat["vol"])
    if feat["ag"] > 60:
        odds -= 1.0
    odds += AWGT * max(-1.0, min(1.0, feat["ac"] * 5.0))
    if feat["dr"] < 1.0:
        odds += DWGT * math.log(max(feat["dr"], 0.05))
    if feat["bj"] >= JRAT:
        odds -= JPEN
    if odds > 30.0:
        odds = 30.0
    if odds < -30.0:
        odds = -30.0
    return odds, sp * evidence
def _drift(games):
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
def rank_snapshot(snap):
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        return []
    drift = _drift(games)
    if drift < -0.08:
        limit, thr = 3, THRD
    elif drift < 0.0:
        limit, thr = 4, THR
    elif drift < 0.12:
        limit, thr = 6, THR
    else:
        limit, thr = MAXP, THR
    sc = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        visits = _int(game.get("visits"), 0)
        if visits <= 0:
            visits = sum(_int(x, 0) for x in (game.get("daily_visits") or []))
        if visits >= ELIG:
            continue
        feat = _feat(game)
        odds, sl = _odds(feat)
        sc.append([1.0 / (1.0 + math.exp(-odds)), odds, sl, feat, gid])
    slopes = [item[2] for item in sc]
    favs = [item[3]["fv"] for item in sc]
    sessions = [item[3]["ss"] for item in sc]
    for item in sc:
        pm = _pct(slopes, item[2])
        pe = 0.5 * (
            _pct(favs, item[3]["fv"])
            + _pct(sessions, item[3]["ss"])
        )
        item.append(
            item[1]
            + PMOM * (pm - 0.5) * 2.0
            + PENG * (pe - 0.5) * 2.0
        )
    if drift < -0.04:
        # Platform shrinking hard: a 4-day launch ramp is the least
        # trustworthy signal in the snap; two weeks of history outranks
        # it. Reorder only — probabilities and the gate are untouched.
        for item in sc:
            if item[3]["nz"] >= 10:
                item[5] += 2.0
    sc.sort(key=lambda item: (-item[5], item[4]))
    picks = [gid for prob, _, _, _, gid, _ in sc if prob >= thr]
    return picks[:limit]
def _find(argv):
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
def _write(path, ranked):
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
    input_path, explicit_out = _find(argv)
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    ranked = []
    stem = "answer"
    try:
        if input_path is not None:
            stem = os.path.splitext(os.path.basename(input_path))[0]
            with open(input_path, "r", encoding="utf-8") as handle:
                snap = json.load(handle)
            ranked = rank_snapshot(snap)
    except Exception:
        ranked = []
    if explicit_out:
        out_path = explicit_out
    else:
        out_path = os.path.join(output_dir, stem + ".out")
    try:
        _write(out_path, ranked)
    except Exception:
        pass
    return 0
if __name__ == "__main__":
    sys.exit(main(sys.argv))
