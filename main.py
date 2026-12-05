"""Undervisited Radar: rank Roblox games by 30-day breakout odds.
Log-odds from Theil-Sen trend, favorites, session, consistency,
volatility, acceleration and decay; week drift sets list size/threshold.
V5: in deep-quiet drift (< -0.04) candidates with >= 10 nonzero days +2.5 sort."""
import json
import math
import os
import statistics
import sys


def _cl(x, a, b):
    return a if x < a else b if x > b else x


def _ts(v):
    n = len(v)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 0.0, v[0]
    s = [(v[j] - v[i]) / (j - i) for i in range(n) for j in range(i + 1, n)]
    m = statistics.median(s)
    return m, statistics.median([v[i] - m * i for i in range(n)])


def _pct(x, xs):
    n = len(xs)
    if n <= 1:
        return 0.5
    return (sum(1 for y in xs if y < x) + 0.5 * sum(1 for y in xs if y == x)) / (n - 1)


def rank_snapshot(snap):
    cs, drs = [], []
    for g in snap.get("games") or []:
        try:
            d = [max(0, int(v)) for v in (g.get("daily_visits") or [])]
            if len(d) >= 14:
                f7, l7 = sum(d[:7]), sum(d[-7:])
                if f7 > 0 and l7 > 0:
                    drs.append(math.log(l7 / f7))
        except Exception:
            continue
    for g in snap.get("games") or []:
        try:
            if not isinstance(g, dict):
                continue
            i = g.get("id")
            if not isinstance(i, str) or not i:
                continue
            d = [max(0, int(v)) for v in (g.get("daily_visits") or [])]
            v = g.get("visits")
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0:
                v = sum(d)
            if v >= 25000:
                continue
            a = g.get("days_since_release")
            a = int(a) if isinstance(a, (int, float)) and not isinstance(a, bool) else 0
            if a <= 0:
                a = len(d) or 14
            k = min(len(d), a)
            w = d[-k:] if k else []
            nz = sum(1 for x in w if x > 0)
            lg = [math.log(x + 1) for x in w]
            sl, ic = _ts(lg)
            fl = max(0.0, math.exp(max(ic + sl * (len(w) - 1), 0)) - 1)
            h = len(lg) // 2
            ac = _ts(lg[h:])[0] - _ts(lg[:h])[0] if len(lg[:h]) >= 2 and len(lg[h:]) >= 2 else 0.0
            rs = _ts(lg[-3:])[0]
            jp = 0.0
            for p, c in zip(w, w[1:]):
                if p >= 20 and c > 0 and c / p > jp:
                    jp = c / p
            df = [lg[t + 1] - lg[t] for t in range(len(lg) - 1)]
            up = sum(1 for x in df if x > 0.02) / len(df) if df else 0.5
            vo = statistics.pstdev(df) if len(df) > 1 else 0.0
            pk = max(w) if w else 0
            li = max([t for t, x in enumerate(w) if x == pk], default=-1)
            dc = w[-1] / pk if pk > 0 and li != len(w) - 1 else 1.0
            fv = g.get("favorites")
            fv = fv if isinstance(fv, (int, float)) and not isinstance(fv, bool) else 0
            fs = _cl(fv / v, 0, 1) if v > 0 else 0.0
            se = g.get("avg_session_min")
            se = max(0.0, se) if isinstance(se, (int, float)) and not isinstance(se, bool) else 0.0
            s = sl
            if rs < -0.2:
                s += 0.5 * (rs + 0.2)
            ev = nz / (nz + 6.0)
            s *= ev
            rt = _cl(s * 0.8, -0.03, min(0.15, 0.04 + 0.012 * nz))
            lv, fu = fl, 0.0
            for _ in range(30):
                lv *= 1 + rt
                fu += lv
            o = (fu + v - 100000) / 30000
            o += _cl(0.5 * (fs - 0.05) * 10, -1, 1)
            o += _cl(0.3 * (se - 13) / 5, -1, 1)
            o += _cl(0.5 * (up - 0.4), -0.5, 0.5)
            o -= min(1, 0.5 * vo)
            if a > 60:
                o -= 1.0
            o += 1.0 * _cl(ac * 5, -1, 1)
            if dc < 1:
                o += 1.0 * math.log(max(dc, 0.05))
            if jp >= 4.0:
                o -= 3.0
            o = _cl(o, -30, 30)
            p = 1 / (1 + math.exp(-o))
            cs.append([i, o, p, s * ev, fs, se, nz])
        except Exception:
            continue
    dr = statistics.median(drs) if drs else 0.0
    if dr < -0.08:
        lim, th = 3, 0.95
    elif dr < 0:
        lim, th = 4, 0.4
    elif dr < 0.12:
        lim, th = 6, 0.4
    else:
        lim, th = 10, 0.4
    rl = [c[3] for c in cs]
    fl_ = [c[4] for c in cs]
    sl_ = [c[5] for c in cs]
    for c in cs:
        sp = _pct(c[3], rl)
        ep = (_pct(c[4], fl_) + _pct(c[5], sl_)) / 2
        c.append(c[1] + 1.5 * (sp - 0.5) * 2 + 1.5 * (ep - 0.5) * 2 + (2.5 if dr < -0.04 and c[6] >= 10 else 0))
    cs.sort(key=lambda c: (-c[7], c[0]))
    return [c[0] for c in cs if c[2] >= th][:lim]


def main():
    out = None
    try:
        if len(sys.argv) > 1:
            out = sys.argv[2] if len(sys.argv) > 2 else None
            with open(sys.argv[1], encoding="utf-8") as f:
                snap = json.load(f)
            pk = rank_snapshot(snap)
        else:
            idir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
            odir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
            ns = sorted(n for n in os.listdir(idir) if n.endswith(".in"))
            if not ns:
                return 0
            os.makedirs(odir, exist_ok=True)
            out = os.path.join(odir, ns[0][:-3] + ".out")
            with open(os.path.join(idir, ns[0]), encoding="utf-8") as f:
                snap = json.load(f)
            pk = rank_snapshot(snap)
    except Exception:
        pk = []
    if out:
        try:
            with open(out, "w", encoding="utf-8") as f:
                f.write(json.dumps({"ranked": pk}, separators=(",", ":")))
            os.chmod(out, 0o644)
        except Exception:
            pass
    else:
        print(json.dumps({"ranked": pk}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
