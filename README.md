# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
bounty: an offline program that reads one snapshot of Roblox game records
and writes a ranked shortlist (at most 10) of the games under 25,000 total
visits most likely to pass 100,000 visits within the following 30 days.

## Usage

The grader runs `python3 -P -s main.py` with the snapshot at
`/input/<id>.in`; the answer goes to `/output/<id>.out` as
`{"ranked": ["g123", ...]}`. For local testing, paths can be passed
explicitly:

```sh
python3 main.py /path/to/case.in /path/to/case.out
```

Python 3.13, standard library only, no network, deterministic (identical
input gives identical output bytes), always exits 0.

## How it ranks

For each eligible game (visits under 25,000):

1. **Trend.** A robust log-linear trend (Theil–Sen) is fitted to the daily
   visits since release, giving a slope and a fitted level at the last day.
   The slope is shrunk toward zero when only a few days of history exist,
   and a sharp decline over the last three days pulls it down further.
2. **Acceleration.** The slope of the last half of the window is compared
   with the slope of the first half: a game still speeding up is worth
   more than one coasting at the same average slope.
3. **Projection.** The next 30 days of daily visits are projected from the
   fitted level at a damped, capped growth rate (viral growth fades; fewer
   observed days cap the rate lower). The score is how far that projection
   plus current visits pass 100,000.
4. **Adjustments.** Favorites share and session length move the odds up or
   down (staying power), as do growth consistency and volatility. Old
   low-visit games are penalised.
5. **Spike guards.** A spike-then-decay (peak day behind the game, latest
   day well below it) is discounted by the log of the last/peak ratio, and
   a single-day jump of 4x or more from a meaningful base is penalised
   hard — in the practice data, no game with such a jump ever broke out
   (0 of 239).
6. **Snapshot context.** Each game's percentile of momentum and of
   engagement within this snapshot reorders the shortlist, so the ranking
   adapts to quiet versus viral weeks instead of relying on absolute
   thresholds alone. The inclusion gate stays absolute, so a dead week
   still yields an empty list.
7. **List length.** The score maps to a probability with a sigmoid; only
   games above a threshold are listed, best first. The list length adapts
   to the week's platform drift (median weekly growth across the whole
   snapshot): viral weeks get up to 10 picks, normal weeks 6, quiet weeks
   4, and a week that looks dead gets at most 3 picks at a near-certainty
   threshold — an empty list when nothing qualifies, which is the only
   passing answer on a week where nothing breaks out.

## Tuning

Constants were fitted on the kit's 12 public practice snapshots (three
quiet, three normal, three viral, three no-breakout weeks) and checked
against a fixed synthetic set of 9 generated weeks (seed 20261205) built
from seven archetypes — steady exponential growers, accelerating games,
one-day spikes, spike-then-decay, flat games, decaying games, and
high-engagement slow burners — with a per-week platform tide, labelled by
simulating each game's next 30 days. Dev result on the public examples:
12 of 13 cases pass their bar (ex1 exact, all three no-breakout weeks
empty, all three viral weeks pass), total 92 of 100 dev points. On the
synthetic set the model picks only growers, accelerators and slow burners
— never a spike, spike-then-decay, flat or decaying game — and outputs an
empty list on all three no-breakout weeks.
