"""Vibration trend classification and onset estimation (make.fun bounty).

Reads each .in file (JSON line with "timestamps" and "values") from
MAKEFUN_INPUT_DIR (default /input) and writes a matching .out JSON line
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR (default /output).

Method (log space throughout):
  1. Floor filter: the largest multiplicative gap in the sorted values
     splits off low inactive ("floor") readings when the low group is
     time-interleaved with the rest or far below it.
  2. insufficient_data rules A (too few active readings) and B (active
     span under 14 days) are applied exactly as the brief states.
  3. Isolated glitches are dropped for fitting (kept for the counts).
  4. Robust changepoint search over winsorised log values compares
     constant / step / linear-rise / spike (up-then-back) models with a
     complexity penalty; guards reject recurring operating-level blocks
     and unconfirmed changes, and rule C (a short elevated tail at the
     very end) maps to insufficient_data.
  5. Onset is refined by a threshold crossing of the smoothed series
     (for a rise, by a slope-and-level window detector).
Only the Python standard library is used.
"""
import json
import math
import os
import statistics
import sys

MED = statistics.median


def floor_filter(t, v):
    """Boolean list: True for active readings, False for floor readings."""
    n = len(v)
    active = [True] * n
    if n < 5:
        return active
    y = [math.log(x) for x in v]
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    gap, k = 0.0, None
    for i in range(1, n):
        if ys[i] - ys[i - 1] > gap:
            gap, k = ys[i] - ys[i - 1], i
    if k is None or gap < math.log(1.45):
        return active
    lower, upper = order[:k], order[k:]
    if len(upper) < 4:
        return active
    ratio = MED([v[i] for i in upper]) / max(MED([v[i] for i in lower]), 1e-300)
    lo_t = [t[i] for i in lower]
    hi_t = [t[i] for i in upper]
    span = max(t) - min(t)
    overlap = min(max(lo_t), max(hi_t)) - max(min(lo_t), min(hi_t))
    if (span > 0 and overlap > 0.4 * span) or ratio > 8:
        for i in lower:
            active[i] = False
    return active


def seg_cost(ys, s):
    if not ys:
        return 0.0
    m = MED(ys)
    return sum(min(((y - m) / s) ** 2, 25.0) for y in ys)


def lin_cost(ts, ys, s):
    """(cost, slope) of a linear fit; a non-positive slope costs as a constant."""
    if len(ys) < 3:
        return seg_cost(ys, s), 0.0

    def ols(tt, yy):
        mt = sum(tt) / len(tt)
        my = sum(yy) / len(yy)
        den = sum((a - mt) ** 2 for a in tt)
        b = sum((a - mt) * (c - my) for a, c in zip(tt, yy)) / den if den > 0 else 0.0
        return my - b * mt, b

    a, b = ols(ts, ys)
    keep = [i for i, (tt, yy) in enumerate(zip(ts, ys)) if abs(yy - (a + b * tt)) <= 5 * s]
    if len(keep) >= 3:
        a, b = ols([ts[i] for i in keep], [ys[i] for i in keep])
    if b <= 0:
        return seg_cost(ys, s), b
    cost = sum(min(((yy - (a + b * tt)) / s) ** 2, 25.0) for tt, yy in zip(ts, ys))
    return cost, b


def search(st, sy, s):
    """Changepoint search on search units (points, or bins for long series).

    Returns (c0, step_c, step_k, rise_c, rise_k, spike_c, sp_k1, sp_k2).
    Indices are unit indices; unit k means the change starts at unit k.
    """
    B = len(st)
    pen_c0 = seg_cost(sy, s)
    step_c, step_k = None, None
    for k in range(4, B - 3):
        c = seg_cost(sy[:k], s) + seg_cost(sy[k:], s)
        if step_c is None or c < step_c:
            step_c, step_k = c, k
    rise_c, rise_k = None, None
    for k in range(4, B - 6):
        clin, _b = lin_cost(st[k:], sy[k:], s)
        c = seg_cost(sy[:k], s) + clin
        if rise_c is None or c < rise_c:
            rise_c, rise_k = c, k
    spike_c, sp1, sp2 = None, None, None
    for k1 in range(4, B - 8):
        cpre = seg_cost(sy[:k1], s)
        for k2 in range(k1 + 3, B - 3):
            c = cpre + seg_cost(sy[k1:k2], s) + seg_cost(sy[k2:], s)
            if spike_c is None or c < spike_c:
                spike_c, sp1, sp2 = c, k1, k2
    return pen_c0, step_c, step_k, rise_c, rise_k, spike_c, sp1, sp2


def smoothed(fy):
    n = len(fy)
    return [MED(fy[max(0, i - 2):min(n, i + 3)]) for i in range(n)]


def refine_onset(ft, fy, pre_level, post_level, s, k_hint):
    shift = post_level - pre_level
    if shift <= 0:
        return None
    thr = pre_level + min(0.35 * shift, max(2.0 * s, 0.1 * shift))
    sm = smoothed(fy)
    start = max(1, k_hint - 6)
    for j in range(start, len(fy)):
        if sm[j] >= thr:
            nxt = sm[j:j + 5]
            if sum(1 for x in nxt if x >= thr) >= min(3, len(nxt)):
                return (ft[j - 1] + ft[j]) / 2
    return None


def rise_onset(ft, fy, pre_m, end_m):
    R = end_m - pre_m
    if R <= 0:
        return None
    n = len(ft)
    sm = smoothed(fy)
    span = ft[-1] - ft[0]
    if span <= 0:
        return None
    W = max(6.0, 0.12 * span)
    avg = R / span
    i = 0
    for j in range(n):
        while i + 1 < j and ft[i + 1] <= ft[j] - W:
            i += 1
        if ft[i] > ft[j] - W or ft[j] - ft[i] <= 0:
            continue
        slope = (sm[j] - sm[i]) / (ft[j] - ft[i])
        if sm[j] > pre_m + 0.22 * R and slope > 0.55 * avg:
            ok = True
            for m2 in range(j, n):
                if ft[m2] > ft[j] + W:
                    break
                if sm[m2] < pre_m + 0.15 * R:
                    ok = False
                    break
            if not ok:
                continue
            thr = pre_m + 0.14 * R
            for m3 in range(i, j + 1):
                if sm[m3] >= thr and all(x >= thr - 0.05 for x in sm[m3:j + 1]):
                    return (ft[m3 - 1] + ft[m3]) / 2 if m3 > 0 else ft[m3]
            return (ft[i] + ft[i + 1]) / 2 if i + 1 < n else ft[i]
    return None


def classify(t, v):
    act = floor_filter(t, v)
    at = [tt for tt, a in zip(t, act) if a]
    av = [vv for vv, a in zip(v, act) if a]
    if len(at) < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    y = [math.log(x) for x in av]
    na = len(at)
    keep = [True] * na
    for i in range(na):
        neigh = [y[j] for j in range(max(0, i - 2), min(na, i + 3)) if j != i]
        if neigh and abs(y[i] - MED(neigh)) > 0.9 and max(neigh) - min(neigh) < 0.6:
            keep[i] = False
    ft = [tt for tt, k in zip(at, keep) if k]
    fy = [yy for yy, k in zip(y, keep) if k]
    fn = len(ft)
    if fn < 10:
        return "insufficient_data", None
    diffs = [abs(fy[i + 1] - fy[i]) for i in range(fn - 1)]
    s = max(0.02, min(1.4826 * MED(diffs) / math.sqrt(2), 0.35)) if diffs else 0.05
    # search units: the points themselves, or ~160 time bins if very long
    if fn <= 220:
        st, sy, unit_start = ft, fy, list(range(fn))
    else:
        width = (ft[-1] - ft[0]) / 160.0 or 1.0
        groups = {}
        for i, tt in enumerate(ft):
            groups.setdefault(int((tt - ft[0]) / width), []).append(i)
        st, sy, unit_start = [], [], []
        for b in sorted(groups):
            idx = groups[b]
            unit_start.append(idx[0])
            st.append(MED([ft[i] for i in idx]))
            sy.append(MED([fy[i] for i in idx]))
    c0, step_c, step_ku, rise_c, rise_ku, spike_c, sp1u, sp2u = search(st, sy, s)
    pen = 30.0

    def to_point(ku):
        return unit_start[ku] if ku < len(unit_start) else fn - 1

    def onset_at(k):
        return (ft[k - 1] + ft[k]) / 2 if 0 < k < fn else ft[min(max(k, 0), fn - 1)]

    # --- spike_recovery, with guards ---
    sp_k1, sp_k2 = to_point(sp1u), to_point(sp2u)
    if 0 < sp_k1 < sp_k2 < fn and spike_c + 2 * pen < c0 \
            and spike_c < step_c + pen and spike_c < rise_c + pen:
        pre_m = MED(fy[:sp_k1])
        mid_m = MED(fy[sp_k1:sp_k2])
        tail_m = MED(fy[sp_k2:])
        sm = smoothed(fy)
        recur, run = False, 0
        for idx in range(fn):
            if sp_k1 <= idx < sp_k2:
                run = 0
                continue
            run = run + 1 if sm[idx] > pre_m + 0.65 * (mid_m - pre_m) else 0
            if run >= 4:
                recur = True
                break
        post_all = ft[sp_k1:]
        if not recur and mid_m - pre_m > max(0.3, 3.5 * s) \
                and mid_m - tail_m > max(0.12, 2.5 * s) \
                and abs(tail_m - pre_m) < max(0.22, 3.5 * s) \
                and sp_k1 >= 6 and len(post_all) >= 7 \
                and post_all[-1] - post_all[0] >= 14:
            on = refine_onset(ft, fy, pre_m, mid_m, s, sp_k1)
            return "spike_recovery", on if on is not None else onset_at(sp_k1)

    # --- step / rise ---
    use_rise = rise_c < step_c - 10
    ku = rise_ku if use_rise else step_ku
    c = rise_c if use_rise else step_c
    k = to_point(ku)
    if c + pen < c0 and 0 < k < fn:
        pre_m = MED(fy[:k])
        post = fy[k:]
        post_m = MED(post)
        shift = post_m - pre_m
        _lc, slope2 = lin_cost(st[ku:], sy[ku:], s)
        rise_amount = slope2 * (ft[-1] - ft[k]) if slope2 > 0 else 0.0
        if shift > max(0.12, 3 * s) or rise_amount > max(0.25, 4 * s):
            pre_span = ft[k - 1] - ft[0]
            post_span = ft[-1] - ft[k]
            if k < 6 or pre_span < 10 or len(post) < 7 or post_span < 14:
                # rule C: short elevated tail at the very end
                post_act = [tt for tt in at if tt >= ft[k]]
                pre_act = [tt for tt in at if tt < ft[k]]
                if pre_act and 2 <= len(post_act) <= 5 \
                        and (at[-1] - (pre_act[-1] + ft[k]) / 2) < 7:
                    return "insufficient_data", None
                return "no_change", None
            if rise_amount > max(0.3, 4 * s):
                end_m = MED(fy[-max(3, fn // 8):])
                on = rise_onset(ft, fy, pre_m, end_m)
                if on is None:
                    on = refine_onset(ft, fy, pre_m, end_m, s, k)
                return "sustained_rise", on if on is not None else onset_at(k)
            if shift > max(0.12, 3 * s):
                on = refine_onset(ft, fy, pre_m, post_m, s, k)
                return "step_stable", on if on is not None else onset_at(k)
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
        try:
            label, onset = classify(t, v)
        except Exception:
            label, onset = "no_change", None
        if label not in ("sustained_rise", "step_stable", "spike_recovery"):
            onset = None
        elif onset is None:
            onset = t[len(t) // 2]
        onset = max(t[0], min(t[-1], onset)) if onset is not None else None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    sys.exit(main())
