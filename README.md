# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A single-file Python program that reads an irregularly sampled vibration
series, identifies its underlying trend, and estimates the start of any
lasting or temporary change — built from scratch for the
[make.fun](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
bounty **u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08**.

No dependencies beyond Python 3.13 and its standard library.

## What it does

Input: one JSON line per case, `{"timestamps": [...], "values": [...]}`,
read from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`).

Output: one JSON line per case, `{"label": ..., "onset_time": ...}`,
written to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is a number for a change and `null`
otherwise.

## How it works

All analysis is done in log space, where multiplicative level changes
become additive shifts, using robust medians throughout so that cycles,
heavy-tailed noise and correlated noise do not move the answer.

1. **Segmentation.** Readings far below the series' high level are
   grouped into runs. A run is an inactive (floor) stretch when the
   level resumes at about the same value afterwards (an interruption)
   or when its level is a tiny fraction (under 6%) of the surrounding
   active level; a long low stretch that is a substantial fraction of
   the next level is a genuine low baseline (for example the foot of
   a large step), not floor. Isolated wild readings are glitches:
   they still count as active readings, but are left out of the
   shape fit.
2. **Rules A/B.** Fewer than 15 active readings, or an active span
   under 14 days, means `insufficient_data`, whatever the shape.
3. **Spike.** The peak is the maximum of a rolling *upper* level
   (median of the top 20% in a 7-reading window), not a rolling
   median, so a low operating level sharing the window cannot dilute
   it. A spike peaks well above the earlier level and the end level
   (measured after the peak has had 10 days to decay), recovers at
   least a third of the way back, and has several elevated readings
   over at least 2 days. A bump on a post-step plateau is rejected:
   if the pre window itself contains a step, the "pre" level is not
   a baseline. Onset is the mid-level threshold crossing at the
   start of the elevated region.
4. **Change point.** Candidates come from a t-statistic scan on a
   rolling upper level (flat across an operating-level switch, jumps
   only at a genuine change), a scan of the binned upper levels, and
   a t-statistic scan on the winsorised log values. A candidate is
   confirmed only when the upper level moves near the split,
   measured on the rolling upper level — a pure mix change leaves
   the upper level unchanged and does not count. The shape after
   the split decides `sustained_rise` versus `step_stable`: the
   upper level of the first 40% of the post segment is compared
   with the last 40% (wide windows, so a long low stretch inside
   the post segment cannot fake a climb). Onset for a step is the
   mid-level threshold crossing; for a rise it is the first
   sustained exceedance of the pre upper level, averaged with the
   join point of a hinge fit on ±7-day smoothed log values and
   clamped to within 5 days of the exceedance.
5. **Rule C.** A clear upward departure only at the very end, with
   2–5 elevated readings and under 7 days of tail, is
   `insufficient_data` — unless it is a restart transient (floor
   readings or a long gap just before it) or a return to an earlier
   high regime, which do not count.
6. **Otherwise** the baseline is essentially unchanged: `no_change`.

The program is fully deterministic: the same input always yields the
same output bytes. It runs well inside the 1.2 s per-case cap (linear
scans with prefix sums; no per-split refits).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Set `MAKEFUN_DEBUG=1` for diagnostics on stderr (the `.out` files are
unaffected).
