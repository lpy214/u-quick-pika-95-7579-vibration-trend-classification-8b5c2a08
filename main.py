#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]} and writes one JSON line per case
to MAKEFUN_OUTPUT_DIR (default /output) with the same file stem:
{"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data. Only the Python standard library is used, and the
program is fully deterministic: the same input always yields the same
bytes. No network, no randomness, no wall-clock use.

Method (all analysis in log space, where multiplicative level changes
become additive shifts, using robust medians throughout so cycles,
heavy-tailed noise and correlated noise do not move the answer):

  1. Segmentation. A reading is a low candidate when it sits far below
     its local level, or far below the series' high level in a run.
     Runs of low candidates are inactive (floor) stretches when the
     level resumes at about the same value afterwards (an interruption
     between similar levels), or when the run's level is a tiny
     fraction (under 6%) of the surrounding active level. A long low
     stretch that is a substantial fraction of the next level is a
     genuine low baseline (for example the foot of a large step), not
     floor. Isolated wild readings are glitches: they still count as
     active readings, but are left out of the shape fit.
  2. Rules A/B. Fewer than 15 active readings, or an active span under
     14 days, means insufficient_data, whatever the shape.
  3. Spike. An elevation that peaks well above both the earlier level
     and the end level, with the end level recovered close to the
     earlier one, is spike_recovery. Levels are tracked with the upper
     operating level (upper-half median), so a change in the mix of
     recurring operating levels cannot mimic a change.
  4. Change point. Candidate splits come from a t-statistic scan over
     winsorised log values and from a scan of the binned upper levels.
     A split is confirmed only when the UPPER level moves (a mix
     change alone does not count) by at least 15% with a clear
     statistic. The shape after the split decides sustained_rise
     (still climbing through the end) versus step_stable (flat
     plateau).
  5. Rule C. A clear upward departure only at the very end, with 2-5
     elevated readings and under 7 days of tail, is insufficient_data
     -- unless it is a restart transient (floor readings or a long gap
     just before it) or a return to an earlier high regime.
  6. Otherwise the baseline is essentially unchanged: no_change.

Onset is the midpoint between the last pre-change reading and the
first post-change reading for steps and spikes; for a sustained rise
it is the join point of a continuous two-segment linear fit in log
space, found by a grid search over split points.
"""

import json
import math
import os
import sys
from pathlib import Path

DEBUG = bool(os.environ.get("MAKEFUN_DEBUG"))

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LN2 = math.log(2.0)
LN3 = math.log(3.0)
LN4 = math.log(4.0)
LN8 = math.log(8.0)


def log(*args):
    if DEBUG:
        print(*args, file=sys.stderr)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def high_level(xs):
    """Level of the high operating state: the median of the top 20% of
    readings. Unlike the upper-half median it still finds the high
    level when the high state is rare (a mix change), and unlike a
    high percentile it is not moved by a few transient readings."""
    if not xs:
        return 0.0
    s = sorted(xs)
    cut = percentile(s, 0.80)
    top = [x for x in xs if x >= cut]
    return median(top) if top else s[-1]


def percentile(sorted_xs, q):
    """Linear-interpolation percentile of an already sorted list."""
    n = len(sorted_xs)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def solve3(a, b):
    """Solve a 3x3 linear system by Gaussian elimination (deterministic)."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, 3):
            f = m[r][col] / m[col][col]
            for c in range(col, 4):
                m[r][c] -= f * m[col][c]
    x = [0.0, 0.0, 0.0]
    for r in (2, 1, 0):
        s = m[r][3] - sum(m[r][c] * x[c] for c in range(r + 1, 3))
        x[r] = s / m[r][r]
    return x


def ols_slope(xs, ys):
    """Least-squares slope of ys on xs."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx


def classify(ts, vs):
    pts = sorted(zip(ts, vs), key=lambda p: p[0])
    T = [float(p[0]) for p in pts]
    V = [float(p[1]) for p in pts]
    n = len(T)
    if n < 4:
        return "insufficient_data", None
    Y = [math.log(v) if v > 0.0 else math.log(1e-12) for v in V]

    # ---- 1. floor stretches vs glitches vs active readings ----
    floor, low_glitch = segment_floor(T, Y)

    active = [k for k in range(n) if not floor[k]]
    if len(active) < 15:
        return "insufficient_data", None
    if T[active[-1]] - T[active[0]] < 14.0:
        return "insufficient_data", None

    # ---- 2. drop isolated glitches from the fitting set ----
    aT = [T[k] for k in active]
    aY = [Y[k] for k in active]
    na = len(active)
    a_glitch = [False] * na
    for idx in range(na):
        if low_glitch[active[idx]]:
            a_glitch[idx] = True
            continue
        neigh = []
        for d in (-2, -1, 1, 2):
            m = idx + d
            if 0 <= m < na:
                neigh.append(aY[m])
        if len(neigh) >= 3:
            med_n = median(neigh)
            if abs(aY[idx] - med_n) > LN3 and (max(neigh) - min(neigh)) < LN2:
                a_glitch[idx] = True
    F = [(aT[k], aY[k]) for k in range(na) if not a_glitch[k]]
    if len(F) < 10:
        F = list(zip(aT, aY))
    FT = [p[0] for p in F]
    FY = [p[1] for p in F]
    nf = len(F)
    log("n=%d active=%d fitting=%d span=%.1f" % (n, na, nf, T[-1] - T[0]))

    # ---- 3. binned profile (per-bin median and upper level) ----
    nb = max(4, min(12, nf // 8))
    prof = []
    for b in range(nb):
        a = b * nf // nb
        c = (b + 1) * nf // nb
        if c <= a:
            continue
        seg = FY[a:c]
        prof.append(
            {
                "t0": FT[a],
                "t1": FT[c - 1],
                "med": median(seg),
                "hi": high_level(seg),
            }
        )

    # ---- 4. spike detection ----
    spike = detect_spike(FT, FY, prof)
    if spike is not None:
        log("spike onset=%.4f" % spike[1])
        return spike

    # ---- 5. change-point candidates and confirmation ----
    split = best_split(FT, FY, prof)
    if split is not None:
        si, tstat, hi_effect, med_effect = split
        log(
            "best split i=%d t=%.1f hi_effect=%.3f med_effect=%.3f"
            % (si, tstat, hi_effect, med_effect)
        )
        return characterise_change(FT, FY, si, prof)

    # ---- 6. rule C: late departure with too little tail ----
    tail = rule_c_tail(FT, FY, prof, floor, T, Y)
    if tail is not None:
        return tail

    # ---- 7. late-departure safety net (floor detection may have failed) ----
    raw = raw_best_split(FT, FY)
    if raw is not None:
        si, tstat, med_effect = raw
        post_n = nf - si
        post_span = FT[-1] - FT[si]
        if med_effect >= math.log(1.5) and (post_n < 7 or post_span < 14.0):
            if not preceded_by_gap_or_floor(FT, si, floor, T, Y):
                log("safety net: late departure, post_n=%d span=%.1f" % (post_n, post_span))
                return "insufficient_data", None

    return "no_change", None


def segment_floor(T, Y):
    """Mark floor (inactive) stretches and isolated low glitches.

    A reading is a low candidate when it is far below its local level
    (nearest 11 readings) or far below the series' high level while
    part of a run. A run of candidates is floor when the level resumes
    at about the same value afterwards, or when the run's level is a
    tiny fraction of the surrounding active level.
    """
    n = len(T)
    sY = sorted(Y)
    high = percentile(sY, 0.95)
    floor = [False] * n
    # local high level: 75th percentile of the nearest 11 readings
    local_high = []
    for i in range(n):
        a = max(0, i - 5)
        b = min(n, i + 6)
        local_high.append(percentile(sorted(Y[a:b]), 0.75))
    cand = []
    for i in range(n):
        locally_low = Y[i] < local_high[i] - LN4
        globally_low = Y[i] < high - LN8
        cand.append(locally_low or globally_low)
    # a globally-low reading only counts when part of a run of >= 2
    cand2 = []
    for i in range(n):
        if not cand[i]:
            cand2.append(False)
        elif Y[i] < local_high[i] - LN4:
            cand2.append(True)
        else:
            run = (i > 0 and cand[i - 1]) or (i + 1 < n and cand[i + 1])
            cand2.append(bool(run))
    low_glitch = [False] * n
    i = 0
    while i < n:
        if not cand2[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cand2[j + 1]:
            j += 1
        run_ys = Y[i : j + 1]
        run_level = median(run_ys)
        before = []
        k = i - 1
        while k >= 0 and len(before) < 10:
            if not cand2[k]:
                before.append(Y[k])
            k -= 1
        after = []
        k = j + 1
        while k < n and len(after) < 10:
            if not cand2[k]:
                after.append(Y[k])
            k += 1
        before_level = median(before) if before else None
        after_level = median(after) if after else None
        is_floor = False
        if before_level is not None and after_level is not None:
            # resumes at about the same level: an interruption
            if abs(before_level - after_level) <= math.log(1.6) and run_level < min(
                before_level, after_level
            ) - LN2:
                is_floor = True
            # or an extremely low value whatever the neighbours do
            if run_level < min(before_level, after_level) - math.log(16.0):
                is_floor = True
        else:
            ctx = before_level if before_level is not None else after_level
            if ctx is None:
                ctx = high
            if run_level < ctx - math.log(16.0):
                is_floor = True
        if is_floor and len(run_ys) >= 2:
            for m in range(i, j + 1):
                floor[m] = True
        elif len(run_ys) == 1 and run_level < high - math.log(16.0):
            low_glitch[i] = True
        i = j + 1
    return floor, low_glitch


def detect_spike(FT, FY, prof):
    """A temporary elevation that returns toward the baseline.

    The peak is the maximum of a rolling UPPER level (median of the
    top 20% in a 7-reading window), not a rolling median: a median
    is diluted whenever a low operating level shares the window with
    the spike, which hides modest spikes. Pre and end levels are
    upper levels too, so all three are comparable."""
    nf = len(FT)
    roll = []
    for j in range(nf):
        a = max(0, j - 3)
        b = min(nf, j + 4)
        roll.append(high_level(FY[a:b]))
    pk = 0
    for j in range(1, nf):
        if roll[j] > roll[pk]:
            pk = j
    peak = roll[pk]
    pt = FT[pk]
    pre_vals = [y for t, y in zip(FT, FY) if t < pt - 5.0]
    if len(pre_vals) < 6:
        pre_vals = FY[: max(6, nf // 4)]
    pre = high_level(pre_vals)
    # Guard: if the pre window itself contains a step (its rolling
    # upper level ends much higher than it starts), the "pre" level
    # is the post-step plateau and a bump on it is not a spike.
    pre_roll = [(t, r) for t, r in zip(FT, roll) if t < pt - 5.0]
    if len(pre_roll) >= 9:
        third = len(pre_roll) // 3
        first_third = median([r for _, r in pre_roll[:third]])
        last_third = median([r for _, r in pre_roll[-third:]])
        if last_third - first_third > math.log(1.4):
            log("spike rejected: step inside pre window")
            return None
    t_start, t_end = FT[0], FT[-1]
    # the last 40% of the series, starting after the peak has had 10
    # days to decay: a shorter window can sit entirely inside one
    # long low operating-level stretch and then hold almost no high
    # readings, which drags the end level down and fakes a recovery
    # after a step; and a window that still contains the spike itself
    # (a late spike) inflates the end level and hides the recovery
    end_start = max(t_start + 0.6 * (t_end - t_start), pt + 10.0)
    end_vals = [y for t, y in zip(FT, FY) if t >= end_start]
    if len(end_vals) < 6:
        end_vals = FY[-max(6, nf // 4) :]
    end = high_level(end_vals)
    # elevated readings near the peak: above pre x 1.25 within +-10 days
    th_el = pre + math.log(1.25)
    elev_ts = [t for t, y in zip(FT, FY) if y > th_el and abs(t - pt) <= 10.0]
    elev_count = len(elev_ts)
    elev_span = (max(elev_ts) - min(elev_ts)) if elev_count >= 2 else 0.0
    a = pk
    while a - 1 >= 0 and FY[a - 1] > th_el:
        a -= 1
    post_count = nf - a
    post_span = FT[-1] - FT[a]
    rec = [
        y
        for t, y in zip(FT, FY)
        if t >= end_start and abs(y - pre) <= math.log(1.3)
    ]
    log(
        "spike? peak=%.3f pre=%.3f end=%.3f elev=%d/%.1fd post=%d/%.1fd rec=%d"
        % (peak, pre, end, elev_count, elev_span, post_count, post_span, len(rec))
    )
    if (
        peak - pre >= math.log(1.4)
        and peak - end >= math.log(1.15)
        and (peak - end) >= 0.35 * (peak - pre)
        and end - pre <= math.log(1.4)
        and elev_count >= 4
        and elev_span >= 2.0
        and post_count >= 7
        and post_span >= 14.0
        and len(rec) >= 3
    ):
        th = 0.5 * (pre + peak)
        j = a
        while j - 1 >= 0 and FY[j - 1] >= th:
            j -= 1
        onset = FT[0] if j == 0 else 0.5 * (FT[j - 1] + FT[j])
        return "spike_recovery", round(onset, 4)
    return None


def _tstats(FT, FY):
    """Winsorised t-statistic for every valid split index."""
    nf = len(FT)
    sY = sorted(FY)
    lo_w = percentile(sY, 0.01)
    hi_w = percentile(sY, 0.99)
    WY = [min(max(y, lo_w), hi_w) for y in FY]
    pref = [0.0]
    pref2 = [0.0]
    for y in WY:
        pref.append(pref[-1] + y)
        pref2.append(pref2[-1] + y * y)

    def mean_var(a, b):
        m = (pref[b] - pref[a]) / (b - a)
        v = (pref2[b] - pref2[a]) / (b - a) - m * m
        return m, max(v, 1e-12)

    out = {}
    for i in range(8, nf - 6):
        if FT[i] - FT[0] < 10.0:
            continue
        if FT[-1] - FT[i] < 14.0:
            continue
        m1, v1 = mean_var(0, i)
        m2, v2 = mean_var(i, nf)
        sp2 = ((i - 1) * v1 + (nf - i - 1) * v2) / max(nf - 2, 1)
        out[i] = (m2 - m1) / math.sqrt(sp2 * (1.0 / i + 1.0 / (nf - i)))
    return out


def raw_best_split(FT, FY):
    """Best split by t-statistic alone (used by the safety net)."""
    stats = _tstats(FT, FY)
    if not stats:
        return None
    i = max(stats, key=lambda k: stats[k])
    effect = median(FY[i:]) - median(FY[:i])
    return (i, stats[i], effect)


def best_split(FT, FY, prof):
    """Confirmed change point, or None.

    Candidates come from the t-statistic scan (top separated maxima)
    and from a scan of the binned upper levels. A candidate is
    confirmed only when the UPPER level moves by at least 15% -- a
    change in the mix of operating levels alone does not count.
    """
    nf = len(FT)
    stats = _tstats(FT, FY)
    candidates = []
    # Rolling upper level: the high level in an 11-reading window.
    # It is flat across an operating-level switch (every window holds
    # high readings) and jumps only at a genuine level change, so a
    # t-scan on it locates a step without being pulled to a switch.
    roll_hi = [high_level(FY[max(0, j - 5) : min(nf, j + 6)]) for j in range(nf)]
    rstats = _tstats(FT, roll_hi)
    if rstats:
        ri = max(rstats, key=lambda k: rstats[k])
        if 8 <= ri <= nf - 7 and FT[ri] - FT[0] >= 10.0 and FT[-1] - FT[ri] >= 14.0:
            candidates.append(ri)
    # The binned upper-level scan goes next: it tracks the high
    # operating level, so a persistent level switch (which dominates
    # the raw t-statistic) does not outrank the genuine change.
    nb = len(prof)
    if nb >= 4:
        his = [b["hi"] for b in prof]
        best_k = None
        best_score = 0.0
        for k in range(2, nb - 1):
            i = k * nf // nb
            if i < 8 or nf - i < 7:
                continue
            if FT[i] - FT[0] < 10.0 or FT[-1] - FT[i] < 14.0:
                continue
            effect = median(his[k:]) - median(his[:k])
            score = effect * math.sqrt(k * (nb - k) / nb)
            if score > best_score:
                best_score = score
                best_k = k
        if best_k is not None:
            candidates.append(best_k * nf // nb)
    if stats:
        sep = max(5, nf // 20)
        for i in sorted(stats, key=lambda k: stats[k], reverse=True):
            if all(abs(i - c) >= sep for c in candidates):
                candidates.append(i)
            if len(candidates) >= 4:
                break
    log("split candidates: %s" % candidates)
    for i in candidates:
        tstat = stats.get(i)
        if tstat is None:
            # binned candidate: t-stat at that index, if valid
            near = [k for k in stats if abs(k - i) <= max(3, nf // 40)]
            tstat = stats[max(near, key=lambda k: stats[k])] if near else 0.0
            i = max(near, key=lambda k: stats[k]) if near else i
        # A candidate is confirmed only if the UPPER level moves near the
        # split (last 40% of the pre segment vs first 40% of the post).
        # A pure mix change leaves the upper level unchanged, so it must
        # not count. The near-split window also keeps a restart
        # transient at the series start (or after a distant floor
        # stretch) from inflating the pre level.
        # Confirmation uses the median of the ROLLING upper level
        # over the near-split windows, not the upper level of the raw
        # readings there. A window that sits inside one long low
        # operating-level stretch holds almost no high readings, so
        # its raw upper level is dragged down and fakes a move; the
        # rolling upper level (11-reading windows) still sees the high
        # readings around the stretch and stays flat across a level
        # switch, while jumping at a genuine change.
        pre_roll = roll_hi[max(0, i - max(6, int(0.4 * i))) : i]
        post_roll = roll_hi[i : i + max(6, int(0.4 * (nf - i)))]
        hi_pre = median(pre_roll)
        hi_post = median(post_roll)
        hi_effect = hi_post - hi_pre
        med_effect = median(FY[i:]) - median(FY[:i])
        log("  cand i=%d t=%.1f hi=%.3f med=%.3f" % (i, tstat, hi_effect, med_effect))
        if hi_effect >= math.log(1.12) and (tstat >= 4.0 or hi_effect >= math.log(1.3)):
            return (i, tstat, hi_effect, med_effect)
    return None


def _upper_half_median(xs):
    """Median of the readings above the median: the level of the upper
    operating state. Immune to how much of the time the series spends
    at the low level, so a mix switch does not move it."""
    if not xs:
        return None
    m = median(xs)
    up = [x for x in xs if x > m]
    return median(up) if up else m


def characterise_change(FT, FY, si, prof):
    """Decide sustained_rise vs step_stable and estimate the onset.

    The rising test compares the UPPER level (median of the readings
    above the median) between the third and fourth time-quartiles of
    the post segment, and the slope of the binned upper level over
    the post segment. Comparing plain medians is fooled by a
    persistent operating-level switch inside the post segment (the
    median jumps while the upper level stays flat); the upper level
    does not move for a step and rises for a rise."""
    nf = len(FT)
    post_span = FT[-1] - FT[si]
    t0 = FT[si]
    # Compare the upper level of the first 40% of the post segment with
    # the last 40%. The windows are wide, so each holds several readings
    # at the high operating level even when a long low stretch sits in
    # the middle of the post segment. A step leaves the upper level
    # flat; a rise moves it up.
    rising = False
    first = [y for t, y in zip(FT, FY) if t0 <= t < t0 + 0.4 * post_span]
    last = [y for t, y in zip(FT, FY) if t >= t0 + 0.6 * post_span]
    if len(first) >= 4 and len(last) >= 4:
        if high_level(last) - high_level(first) >= math.log(1.15):
            rising = True
    log("change: rising=%s n_first=%d n_last=%d" % (rising, len(first), len(last)))
    if rising:
        onset = rise_onset(FT, FY, si)
        return "sustained_rise", round(onset, 4)
    med_pre = median(FY[:si])
    med_post = median(FY[si:])
    th = 0.5 * (med_pre + med_post)
    j = si
    while j > 0 and FY[j - 1] >= th:
        j -= 1
    while j < nf and FY[j] < th:
        j += 1
    if j == 0:
        onset = FT[0]
    elif j >= nf:
        onset = FT[-1]
    else:
        onset = 0.5 * (FT[j - 1] + FT[j])
    onset = min(max(onset, FT[0]), FT[-1])
    return "step_stable", round(onset, 4)


def _hinge_best(FT, FY):
    """Best join point of a continuous two-segment linear fit in log
    space (flat-ish before, steeper after), by grid search. Returns
    the index j of the join (onset is the midpoint between readings
    j-1 and j) or None."""
    nf = len(FT)
    t_mid = 0.5 * (FT[0] + FT[-1])
    t_span = max(FT[-1] - FT[0], 1e-9)
    U = [(t - t_mid) / t_span for t in FT]
    pu = [0.0]
    pu2 = [0.0]
    py = [0.0]
    puy = [0.0]
    py2 = [0.0]
    for u, y in zip(U, FY):
        pu.append(pu[-1] + u)
        pu2.append(pu2[-1] + u * u)
        py.append(py[-1] + y)
        puy.append(puy[-1] + u * y)
        py2.append(py2[-1] + y * y)

    def seg(a, b, p):
        return p[b] - p[a]

    total_y2 = py2[nf]
    best = None
    for j in range(6, nf - 6):
        tau = U[j]
        nh = nf - j
        su_post = seg(j, nf, pu)
        su2_post = seg(j, nf, pu2)
        sy_post = seg(j, nf, py)
        suy_post = seg(j, nf, puy)
        sh = su_post - nh * tau
        suh = su2_post - tau * su_post
        sh2 = su2_post - 2.0 * tau * su_post + nh * tau * tau
        shy = suy_post - tau * sy_post
        su = pu[nf]
        su2 = pu2[nf]
        sy = py[nf]
        suy = puy[nf]
        m = [
            [float(nf), su, sh],
            [su, su2, suh],
            [sh, suh, sh2],
        ]
        rhs = [sy, suy, shy]
        coef = solve3(m, rhs)
        if coef is None:
            continue
        # coef[2] is the slope change at the join: must be a rise
        if coef[2] <= 0.1:
            continue
        sse = total_y2 - (coef[0] * sy + coef[1] * suy + coef[2] * shy)
        if best is None or sse < best[0]:
            best = (sse, j)
    return best[1] if best is not None else None


def _smooth(FT, FY, half_width=7.0):
    """Centred moving average of the log values over +-half_width days."""
    nf = len(FT)
    out = []
    for i in range(nf):
        lo = i
        while lo > 0 and FT[i] - FT[lo - 1] <= half_width:
            lo -= 1
        hi = i
        while hi + 1 < nf and FT[hi + 1] - FT[i] <= half_width:
            hi += 1
        out.append(sum(FY[lo : hi + 1]) / (hi - lo + 1))
    return out


def rise_onset(FT, FY, si):
    """Onset of a sustained rise.

    Primary estimator: the first sustained exceedance of the pre
    upper level x 1.2 -- where the level actually departs. A hinge
    (flat + linear) join point, fitted to the log values smoothed
    over +-7 days, is the fallback; hinge joins land late on a slow
    rise, because the level difference is biggest late. Falls back
    to the scan split when the search lands on an edge."""
    nf = len(FT)
    j_plain = _hinge_best(FT, FY)
    sm = _smooth(FT, FY, 7.0)
    j_sm = _hinge_best(FT, sm)
    # The pre level is the UPPER level before the split, not the
    # median: the median sits at the low operating level whenever the
    # pre segment is mostly low readings, and then the first high
    # reading already "exceeds" it.
    pre_level = high_level(FY[:si]) if si > 0 else FY[0]
    exceed = None
    for k in range(5, nf - 2):
        if (
            FY[k] > pre_level + math.log(1.2)
            and FY[k + 1] > pre_level + math.log(1.2)
            and FY[k + 2] > pre_level + math.log(1.2)
        ):
            exceed = 0.5 * (FT[k - 1] + FT[k])
            break
    hinge_plain = 0.5 * (FT[j_plain - 1] + FT[j_plain]) if j_plain is not None else None
    hinge_sm = 0.5 * (FT[j_sm - 1] + FT[j_sm]) if j_sm is not None else None
    log("rise_onset plain=%s smooth=%s exceed=%s" % (hinge_plain, hinge_sm, exceed))
    # Primary: first sustained exceedance of the pre upper level.
    # The hinge joins land late on a slow rise (the level difference
    # is biggest late), while the exceedance marks where the level
    # actually departs. The exceedance alone can land late when the
    # pre-onset readings wobble just below the threshold, and the
    # smoothed hinge alone lands early on that wobble; averaging
    # them, clamped to within 5 days of the exceedance, splits the
    # difference.
    if exceed is not None:
        if hinge_sm is not None and 8 < j_sm < nf - 9:
            onset = 0.5 * (exceed + hinge_sm)
            onset = min(max(onset, exceed - 5.0), exceed + 5.0)
            log("rise_onset combined=%.4f" % onset)
            return min(max(onset, FT[0]), FT[-1])
        return min(max(exceed, FT[0]), FT[-1])
    for j, onset in ((j_sm, hinge_sm), (j_plain, hinge_plain)):
        if j is not None and 8 < j < nf - 9:
            return min(max(onset, FT[0]), FT[-1])
    return 0.5 * (FT[si - 1] + FT[si])


def preceded_by_gap_or_floor(FT, si, floor, T, Y):
    """True when the change at fitting index si follows an inactive
    stretch (a long time gap) or floor readings: a restart transient,
    not a genuine late change."""
    if si == 0:
        return False
    if FT[si] - FT[si - 1] >= 5.0:
        return True
    t_change = FT[si]
    for k in range(len(T)):
        if floor[k] and t_change - 7.0 <= T[k] < t_change:
            return True
    return False


def rule_c_tail(FT, FY, prof, floor, T, Y):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings and under 7 days of tail, is
    insufficient_data -- unless it is a restart transient, a return to
    an earlier high regime, or a lone glitch."""
    nf = len(FT)
    t_start, t_end = FT[0], FT[-1]
    pre_vals = [y for t, y in zip(FT, FY) if t < t_end - 7.0]
    if len(pre_vals) < 6:
        pre_vals = FY[:-5] or FY
    base = high_level(pre_vals)
    k = 0
    while k < nf and FY[nf - 1 - k] > base + math.log(1.25):
        k += 1
    if k < 2:
        return None
    if k >= 7:
        return None
    mid = 0.5 * (FT[nf - 1 - k] + FT[nf - k])
    tail_span = t_end - mid
    log("rule C? k=%d tail_span=%.1f base=%.3f" % (k, tail_span, base))
    if tail_span >= 7.0:
        return None
    t_first_tail = FT[nf - k]
    for kk in range(len(T)):
        if floor[kk] and t_first_tail - 7.0 <= T[kk] < t_first_tail:
            log("rule C excluded: restart transient")
            return None
    if nf - k >= 1 and FT[nf - k] - FT[nf - 1 - k] >= 5.0:
        log("rule C excluded: gap before tail")
        return None
    tail_level = median(FY[nf - k :])
    earlier = [b["hi"] for b in prof if b["t1"] < FT[nf - k]]
    if earlier and abs(tail_level - max(earlier)) <= math.log(1.2):
        log("rule C excluded: return to earlier high regime")
        return None
    return "insufficient_data", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    return label, onset


def main(argv):
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    in_files = sorted(in_dir.glob("*.in"))
    if not in_files:
        print("no .in files in %s" % in_dir, file=sys.stderr)
        return 1
    for in_path in in_files:
        out_path = out_dir / (in_path.stem + ".out")
        label, onset = process_file(in_path, out_path)
        print("%s -> %s onset=%s" % (in_path.name, label, onset))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
