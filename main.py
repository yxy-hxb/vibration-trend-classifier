"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} per .in file in
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
in MAKEFUN_OUTPUT_DIR.  Python 3.13 standard library only, deterministic.

Method (all statistics robust, in log10 amplitude space):
  1. Separate low "floor" readings logged while the machine is inactive
     (lowest well-separated tight cluster in sorted log-values) from active
     readings.  Tiny low clusters (<=2 points) are treated as glitches:
     they still count as active readings for the data-sufficiency rules.
  2. insufficient_data rules A (<15 active readings) and B (active span
     < 14 days) are applied exactly as specified.
  3. Isolated glitches are flagged with a leave-one-out median filter and
     excluded from fitting (their timestamps still count for rules A/B/C).
  4. Shape analysis on a binned, smoothed baseline curve (start level, end
     level, interior peak) plus exhaustive changepoint scans on the points:
       - a two-split scan (constant / constant / constant) finds a spike
         episode: high middle segment that recovers at least halfway back
         toward the start level;
       - a one-split step scan finds a persistent level shift; if the
         curve keeps rising after the shift (post-segment slope, gain
         after the midpoint crossing, or a hinge fitting much better
         than a step) the change is a sustained_rise, whose onset is
         the walk-back crossing of the smoothed curve (hinge scans
         as fallback), otherwise it is a step_stable.
  5. The reported onset is the midpoint between the two cleaned active
     readings bracketing the chosen split.
  6. Confirmation requirements (pre >=6 readings spanning >=10 days,
     post >=7 readings spanning >=14 days) and the tail rule C
     (2..5 elevated readings, tail span < 7 days -> insufficient_data)
     are enforced before a change label is emitted.
"""

import json
import math
import os
from pathlib import Path


# ---------------------------------------------------------------- utilities

def median(a):
    s = sorted(a)
    n = len(s)
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mean(a):
    return sum(a) / len(a) if a else 0.0


def mad_sigma(a):
    """Robust sigma from median absolute deviation."""
    if not a:
        return 0.0
    med = median(a)
    return 1.4826 * median([abs(x - med) for x in a])


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def trimmed_level(vals, drop_high):
    """Median of edge bins, dropping the single most extreme bin on the
    side a start/end transient would bias (restart overshoot at the
    start, a dip at the end)."""
    if len(vals) >= 4:
        s = sorted(vals)
        s = s[:-1] if drop_high else s[1:]
        return median(s)
    return median(vals)


# ------------------------------------------------------------- floor split

def floor_mask(y, cap=0.75):
    """Boolean mask marking low inactive (floor) readings.

    Scans gaps in sorted log-values from the bottom: the first (lowest)
    gap of >= 0.15 dex whose lower side is a tight cluster (spread
    <= 0.60 dex, at most `cap` of points) sitting >= 0.55 dex below the
    median of everything above it is the floor boundary.  A lower side
    of <= 2 points is a glitch pair, not a floor: it stays "active".
    """
    n = len(y)
    mask = [False] * n
    if n < 8:
        return mask
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    for j in range(n - 1):
        lower_n = j + 1
        if lower_n > cap * n:
            break
        gap = ys[j + 1] - ys[j]
        if gap < 0.15:
            continue
        # lower side tightness, robust to a stray glitch at its edge:
        # 10th..90th percentile spread of the lower cluster
        q10 = ys[int(0.10 * j)]
        q90 = ys[int(0.90 * j)]
        if q90 - q10 > 0.60:
            continue
        # medians read straight off the sorted array (O(1) per gap)
        lo_med = ys[lower_n // 2] if lower_n % 2 else \
            0.5 * (ys[lower_n // 2 - 1] + ys[lower_n // 2])
        up_n = n - lower_n
        up_med = ys[lower_n + up_n // 2] if up_n % 2 else \
            0.5 * (ys[lower_n + up_n // 2 - 1] + ys[lower_n + up_n // 2])
        sep = up_med - lo_med
        if sep < 0.55:
            continue
        if lower_n <= 2:
            return mask  # glitch pair: keep as active
        for k in range(lower_n):
            mask[order[k]] = True
        return mask
    return mask


# ---------------------------------------------------------- glitch flagging

def loo_residuals(y):
    n = len(y)
    out = []
    for i in range(n):
        idx = [j for j in (i - 2, i - 1, i + 1, i + 2) if 0 <= j < n]
        if idx:
            out.append(y[i] - median([y[j] for j in idx]))
        else:
            out.append(0.0)
    return out


def glitch_mask(t, y):
    """Flag isolated spikes/dips via a leave-one-out median filter."""
    n = len(y)
    mask = [False] * n
    if n < 7:
        return mask
    resid = loo_residuals(y)
    sig = mad_sigma(resid)
    thr = max(0.28, 5.5 * sig)
    for i in range(n):
        if abs(resid[i]) > thr:
            mask[i] = True
    return mask


# ------------------------------------------------------------------- bins

def make_bins(t, y, target=60):
    """Consecutive-index bins -> (bin_t, bin_y) medians, plus bin size."""
    n = len(y)
    bs = max(4, -(-n // target))
    bt, by = [], []
    for s in range(0, n, bs):
        bt.append(median(t[s:s + bs]))
        by.append(median(y[s:s + bs]))
    return bt, by, bs


def smooth3(a):
    out = []
    for i in range(len(a)):
        lo = max(0, i - 1)
        hi = min(len(a), i + 2)
        out.append(median(a[lo:hi]))
    return out


def robust_slope(t, y):
    """Theil-Sen-like slope on a (possibly binned) series, subsampled."""
    n = len(y)
    if n < 3:
        return 0.0
    pts = list(zip(t, y))
    if n > 40:  # thin out deterministically
        step = n / 40.0
        pts = [pts[int(i * step)] for i in range(40)]
        n = len(pts)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dt = pts[j][0] - pts[i][0]
            if dt > 1e-9:
                slopes.append((pts[j][1] - pts[i][1]) / dt)
    if not slopes:
        return 0.0
    return median(slopes)


# --------------------------------------------------------- changepoint scan

class Prefix:
    """Prefix sums over (clipped) log-values for O(1) segment queries."""

    def __init__(self, t, y):
        self.t = t
        n = len(y)
        self.sy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            self.sy[i + 1] = self.sy[i] + y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]
            self.st[i + 1] = self.st[i] + t[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]

    def seg_mean(self, a, b):
        return (self.sy[b] - self.sy[a]) / (b - a)

    def sse_const(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = self.sy[b] - self.sy[a]
        return (self.syy[b] - self.syy[a]) - s * s / m


def scan_step(pfx, n, min_pre, min_post):
    """Best one-split (const|const) split index and SSE."""
    best_k, best_sse = -1, None
    for k in range(min_pre, n - min_post + 1):
        sse = pfx.sse_const(0, k) + pfx.sse_const(k, n)
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k, best_sse


def scan_hinge(pfx, t, n, min_pre, min_post):
    """Best continuous hinge split: flat at the pre mean up to tau, then
    a non-negative linear ramp.  Returns (k, sse, slope)."""
    best_k, best_sse, best_slope = -1, None, 0.0
    for k in range(min_pre, n - min_post + 1):
        tau = 0.5 * (t[k - 1] + t[k]) if 0 < k < n else t[k]
        m0 = k
        s0 = pfx.sy[k]
        base = s0 / m0 if m0 else 0.0
        sse_pre = pfx.sse_const(0, k)
        m = n - k
        sy = pfx.sy[n] - pfx.sy[k]
        syy = pfx.syy[n] - pfx.syy[k]
        st = pfx.st[n] - pfx.st[k]
        stt = pfx.stt[n] - pfx.stt[k]
        sty = pfx.sty[n] - pfx.sty[k]
        su = st - m * tau
        suu = stt - 2.0 * tau * st + m * tau * tau
        suy = sty - tau * sy - base * su
        slope = suy / suu if suu > 1e-12 else 0.0
        if slope < 0.0:
            slope = 0.0
        syy0 = syy - 2.0 * base * sy + m * base * base
        sse = sse_pre + syy0 - slope * suy
        if best_sse is None or sse < best_sse:
            best_sse, best_k, best_slope = sse, k, slope
    return best_k, best_sse, best_slope


def scan_hinge_power(t, y, power, min_pre=6, min_post=3):
    """Best hinge split with post shape (t-tau)**power: returns (k, sse).
    O(n^2); call on points for moderate n, on bin medians for large n."""
    n = len(y)
    best_k, best_sse = -1, None
    for k in range(min_pre, n - min_post + 1):
        tau = 0.5 * (t[k - 1] + t[k])
        base = sum(y[:k]) / k
        sse = 0.0
        for i in range(k):
            d = y[i] - base
            sse += d * d
        num = den = 0.0
        for i in range(k, n):
            u = (t[i] - tau) ** power
            num += u * (y[i] - base)
            den += u * u
        a = max(0.0, num / den) if den > 0 else 0.0
        for i in range(k, n):
            u = (t[i] - tau) ** power
            d = y[i] - base - a * u
            sse += d * d
        if best_sse is None or sse < best_sse:
            best_sse, best_k = sse, k
    return best_k, best_sse


def walk_back_onset(bt, by, L0, L1, frac=0.15):
    """Last bin time at which the smoothed curve was still within
    frac of the total rise above the start level."""
    cut = L0 + frac * (L1 - L0)
    last = 0
    for i, val in enumerate(by):
        if val <= cut:
            last = i
    return bt[last]


def cross_time(ct, cy, L0, L1, frac):
    """Interpolated last time the curve (ct, cy) was at or below
    L0 + frac*(L1-L0), walking back from the end."""
    cut = L0 + frac * (L1 - L0)
    last = -1
    for i, val in enumerate(cy):
        if val <= cut:
            last = i
    if last < 0:
        return ct[0]
    if last >= len(ct) - 1:
        return ct[-1]
    y0, y1 = cy[last], cy[last + 1]
    if y1 <= y0:
        return ct[last]
    w = (cut - y0) / (y1 - y0)
    return ct[last] + w * (ct[last + 1] - ct[last])


def scan_two_split(pfx, n, min_pre, min_mid, min_post):
    """Best two-split (const|const|const): returns (k1, k2, sse)."""
    best = (None, -1, -1)
    pre_sse = [pfx.sse_const(0, k) for k in range(n + 1)]
    post_sse = [pfx.sse_const(k, n) for k in range(n + 1)]
    for k1 in range(min_pre, n - min_mid - min_post + 1):
        base = pre_sse[k1]
        if best[0] is not None and base >= best[0]:
            continue
        for k2 in range(k1 + min_mid, n - min_post + 1):
            sse = base + pfx.sse_const(k1, k2) + post_sse[k2]
            if best[0] is None or sse < best[0]:
                best = (sse, k1, k2)
    return best[1], best[2], best[0]


# -------------------------------------------------------------- classifier

def classify(timestamps, values):
    """Return (label, onset_time_or_None)."""
    t = [float(x) for x in timestamps]
    v = [float(x) for x in values]
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(x) if x > 0 else -30.0 for x in v]

    # ---- floor / active separation
    fm = floor_mask(y)
    # Guard: a low cluster forming a pure time-prefix with active-like
    # density and span is a pre-step baseline, not a floor (a floor
    # prefix is the machine being off: sparse logging, and what follows
    # spans < 14 days in the rule-B cases).
    if any(fm) and not all(fm):
        f_t = [t[i] for i in range(n) if fm[i]]
        h_t = [t[i] for i in range(n) if not fm[i]]
        if max(f_t) < min(h_t) and len(f_t) >= 6 \
                and f_t[-1] - f_t[0] >= 10.0 \
                and h_t[-1] - h_t[0] >= 14.0 and len(h_t) >= 15:
            d_f = len(f_t) / max(1e-9, f_t[-1] - f_t[0])
            d_h = len(h_t) / max(1e-9, h_t[-1] - h_t[0])
            if d_f >= 0.45 * d_h:
                fm = [False] * n
    # Secondary pass: a dominant floor (>75% of readings) with a small
    # or short active remainder is rule A / rule B territory.  A clean
    # high suffix spanning >= 14 days is a step candidate instead and
    # must not be swallowed as floor.
    if not any(fm):
        fm2 = floor_mask(y, cap=0.92)
        if any(fm2):
            lo_t = [t[i] for i in range(n) if fm2[i]]
            hi_t = [t[i] for i in range(n) if not fm2[i]]
            hi_span = hi_t[-1] - hi_t[0] if len(hi_t) >= 2 else 0.0
            is_suffix = max(lo_t) < min(hi_t)
            if not (is_suffix and hi_span >= 14.0) \
                    and (len(hi_t) < 15 or hi_span < 14.0):
                fm = fm2
    # Fallback: when no clean gap separates floor from active (clusters
    # overlap), a 2-means split can still expose a rule-A / rule-B
    # structure: a majority low cluster plus a small high cluster that
    # is either scattered (A) or a short suffix (B).  A high suffix
    # spanning >= 14 days is a step candidate and is left alone, as is
    # a single interior block (a spike).
    if not any(fm) and n >= 20:
        srt = sorted(y)
        c1, c2 = srt[n // 5], srt[4 * n // 5]
        for _ in range(30):
            g1 = [x for x in y if abs(x - c1) <= abs(x - c2)]
            g2 = [x for x in y if abs(x - c1) > abs(x - c2)]
            if not g1 or not g2:
                break
            n1, n2 = mean(g1), mean(g2)
            if abs(n1 - c1) < 1e-12 and abs(n2 - c2) < 1e-12:
                break
            c1, c2 = n1, n2
        lo_c, hi_c = min(c1, c2), max(c1, c2)
        if hi_c - lo_c >= 0.40:
            bound = 0.5 * (lo_c + hi_c)
            fm3 = [yy <= bound for yy in y]
            n_lo, n_hi = sum(fm3), n - sum(fm3)
            if n_lo >= n_hi and 1 <= n_hi:
                hi_t = [t[i] for i in range(n) if not fm3[i]]
                lo_t = [t[i] for i in range(n) if fm3[i]]
                hi_span = hi_t[-1] - hi_t[0] if n_hi >= 2 else 0.0
                is_suf = max(lo_t) < min(hi_t)
                # temporal runs of high points: scattered active
                # readings (rule A) form many runs; a spike forms one
                runs = 0
                prev_hi = False
                for i in range(n):
                    if not fm3[i] and not prev_hi:
                        runs += 1
                    prev_hi = not fm3[i]
                hi_y = sorted(y[i] for i in range(n) if not fm3[i])
                hi_spread = hi_y[int(0.9 * (n_hi - 1))] - \
                    hi_y[int(0.1 * (n_hi - 1))] if n_hi >= 3 else 0.0
                if (n_hi < 15 and not is_suf and runs >= 4
                        and hi_spread <= 0.45) or \
                        (is_suf and hi_span < 14.0):
                    fm = fm3
    a_t = [t[i] for i in range(n) if not fm[i]]
    a_y = [y[i] for i in range(n) if not fm[i]]
    na = len(a_t)

    # ---- rules A and B (active readings include glitches)
    if na < 15:
        return "insufficient_data", None
    if a_t[-1] - a_t[0] < 14.0:
        return "insufficient_data", None

    # ---- cleaned series for fitting (glitches removed)
    gm = glitch_mask(a_t, a_y)
    c_t = [a_t[i] for i in range(na) if not gm[i]]
    c_y = [a_y[i] for i in range(na) if not gm[i]]
    if len(c_t) < 12:  # pathological glitch density: fall back to active
        c_t, c_y = a_t, a_y
    nc = len(c_t)

    # ---- noise scale from leave-one-out residuals
    sig_pt = mad_sigma(loo_residuals(c_y)) if nc >= 7 else 0.02
    if sig_pt <= 1e-6:
        sig_pt = 0.01

    # ---- binned, smoothed baseline curve (shape overview)
    bt, by_raw, bs = make_bins(c_t, c_y)
    by = smooth3(by_raw)
    nb = len(by)
    sig_bin = sig_pt / math.sqrt(bs) * 1.25
    thr = max(0.05, 3.2 * sig_bin)

    k_edge = max(2, int(round(nb * 0.2)))
    L0 = trimmed_level(by[:k_edge], drop_high=True)
    L1 = trimmed_level(by[-k_edge:], drop_high=False)
    end_up = L1 - L0



    # clipped copy for changepoint scans (tames heavy tails)
    med_all = median(c_y)
    yc = [clamp(x, med_all - 1.5, med_all + 1.5) for x in c_y]
    pfx = Prefix(c_t, yc)

    def onset_mid(k):
        if k <= 0:
            return c_t[0]
        if k >= nc:
            return c_t[-1]
        return 0.5 * (c_t[k - 1] + c_t[k])

    def counts_at(tau):
        """(pre_n, pre_span, post_n, post_span) on raw active readings."""
        pre = [x for x in a_t if x < tau]
        post = [x for x in a_t if x >= tau]
        pre_span = (pre[-1] - pre[0]) if len(pre) >= 2 else 0.0
        post_span = (post[-1] - post[0]) if len(post) >= 2 else 0.0
        return len(pre), pre_span, len(post), post_span

    def confirmed(tau):
        pn, ps, qn, qs = counts_at(tau)
        return pn >= 6 and ps >= 10.0 and qn >= 7 and qs >= 14.0

    def tail_rule_c(k):
        """Rule C for a split whose post segment starts at cleaned idx k."""
        tau = onset_mid(k)
        post_clean = [i for i in range(na) if a_t[i] >= tau and not gm[i]]
        if not (2 <= len(post_clean) <= 5):
            return False
        pre_times = [x for x in a_t if x < tau]
        if not pre_times or not post_clean:
            return False
        first_elev = a_t[post_clean[0]]
        mid = 0.5 * (pre_times[-1] + first_elev)
        if a_t[-1] - mid >= 7.0:
            return False
        pre_med = median([a_y[i] for i in range(na) if a_t[i] < tau])
        post_med = median([a_y[i] for i in post_clean])
        if post_med - pre_med < thr:
            return False
        tail_y = [a_y[i] for i in post_clean]
        if len(tail_y) >= 3 and tail_y[-1] < tail_y[0] - 0.5 * thr and \
                robust_slope([a_t[i] for i in post_clean], tail_y) < 0:
            return False  # decaying tail: restart transient, not rule C
        early = [a_y[i] for i in range(na) if a_t[i] < pre_times[-1] - 7.0]
        if len(early) >= 5 and abs(median(early) - post_med) < thr and \
                median(early) > pre_med + thr:
            return False  # return to an earlier high regime, not rule C
        return True

    def unconfirmed_tail(k):
        """Decide a change candidate that fails confirmation: rule C and
        the ambiguous short-tail zone both read as insufficient_data;
        a too-early change reads as a temporary effect (no_change)."""
        tau = onset_mid(k)
        pn, ps, qn, qs = counts_at(tau)
        if pn < 6 or ps < 10.0:
            return "no_change", None
        if tail_rule_c(k):
            return "insufficient_data", None
        if qs < 14.0 or qn < 7:
            return "insufficient_data", None
        return "no_change", None

    def rise_onset(k_s, tau_s, eff_s, end_up_, thr_):
        """Onset for a sustained rise:
        - starts with a jump (two-stage): the step split itself;
        - otherwise: the median of three walk-back variants at the
          12-13% level crossing (see below), with hinge estimates as
          confirmation fallbacks."""
        pre_tail = median(c_y[max(0, k_s - 3):k_s])
        post_head = median(c_y[k_s:k_s + 3])
        if post_head - pre_tail > max(thr_, 0.30 * end_up_):
            return tau_s
        # Convex-hinge candidate: an accelerating (power 1.3-1.8)
        # sustained rise is nearly flat just after onset, so the
        # walk-back ensemble below lags its true onset by ~10 days.
        # A power hinge fitted on the binned curve can recover it --
        # but only when it clearly beats the linear hinge (SSE ratio
        # < 0.85 on the same bins) and its tau passes confirmation;
        # per-shape model fits proved too noisy to route on without
        # that margin, so anything weaker keeps the ensemble onset.
        tau_p = None
        if nb >= 10:
            med_b = median(by)
            yb = [clamp(x, med_b - 1.5, med_b + 1.5) for x in by]
            pfx_b = Prefix(bt, yb)
            _, sse_h_b, _ = scan_hinge(pfx_b, bt, nb, 6, 3)
            taus_p, sse_p = [], None
            for pw in (1.3, 1.5, 1.8):
                k_pw, sse_pw = scan_hinge_power(bt, yb, pw)
                if sse_pw is None:
                    continue
                taus_p.append(0.5 * (bt[k_pw - 1] + bt[k_pw])
                              if 0 < k_pw < nb else bt[0])
                if sse_p is None or sse_pw < sse_p:
                    sse_p = sse_pw
            if taus_p and sse_h_b and sse_p is not None \
                    and sse_p < 0.85 * sse_h_b:
                raw_p = median(taus_p)
                k_wp = min(range(nc), key=lambda i: abs(c_t[i] - raw_p))
                tau_p = onset_mid(max(1, k_wp))
                if confirmed(tau_p):
                    return tau_p
        # Primary estimator: median of three walk-back variants of
        # the binned curve, whose lag behind the true onset is the
        # most stable signal available at this noise level (per-shape
        # model fits proved too noisy to route on): the plain bin
        # walk-back at 12%, the interpolated crossing at 13%, and
        # that crossing shifted back by 15% of the 13%->50% span
        # (partial lag correction).
        def wb_tau(frac):
            wb = walk_back_onset(bt, by, L0, L1, frac)
            k_w = min(range(nc), key=lambda i: abs(c_t[i] - wb))
            return onset_mid(max(1, k_w))
        def ct_tau(est_time):
            k_w = min(range(nc), key=lambda i: abs(c_t[i] - est_time))
            return onset_mid(max(1, k_w))
        tau_w = wb_tau(0.12)
        t15 = cross_time(bt, by, L0, L1, 0.13)
        t50 = cross_time(bt, by, L0, L1, 0.50)
        tau_i = ct_tau(t15)
        if t50 > t15 + 0.5:
            tau_c = ct_tau(t15 - 0.15 * (t50 - t15))
        else:
            tau_c = tau_w
        tau_ens = median([tau_w, tau_i, tau_c])
        if confirmed(tau_ens):
            return tau_ens
        if confirmed(tau_w):
            return tau_w
        k_h, _, slope_h = scan_hinge(pfx, c_t, nc, 6, 3)
        tau_h = onset_mid(k_h)
        cands = [tau_h, tau_w]
        if nc <= 700:
            k_p, _ = scan_hinge_power(c_t, yc, 0.65)
            cands.append(onset_mid(k_p))
        cands = [c for c in cands if confirmed(c)]
        if cands:
            return median(cands)
        if slope_h > 0 and confirmed(tau_h):
            return tau_h
        return tau_s

    # ------------------------------------------------ spike: two-split scan
    # Work on points when feasible; for long series stride-sample the
    # cleaned points to ~800 (keeps multi-day episodes resolvable in
    # time, unlike wide index bins over long spans).
    if nc <= 420:
        s_t, s_y, s_pfx, s_bs = c_t, yc, pfx, 1
    else:
        stride_s = -(-nc // 800)
        s_t = c_t[::stride_s]
        s_y = yc[::stride_s]
        s_pfx = Prefix(s_t, s_y)
        s_bs = stride_s
    sn = len(s_t)
    if sn >= 6 + 3 + 4:
        k1, k2, _ = scan_two_split(s_pfx, sn, 6, 3, 4)
        if k1 is not None and k1 >= 0:
            pre_m = s_pfx.seg_mean(0, k1)
            mid_m = s_pfx.seg_mean(k1, k2)
            post_m = s_pfx.seg_mean(k2, sn)
            height = mid_m - pre_m
            drop = mid_m - post_m
            if height > max(0.10, 2.8 * sig_bin) and drop > 0.45 * height \
                    and drop > 0.8 * thr:
                # refine onset on points within the first split's window
                lo_k = max(6, (k1 - 1) * s_bs)
                hi_k = min(nc - 4, (k1 + 1) * s_bs + 1)
                end_k = min(nc, k2 * s_bs + (s_bs if s_bs > 1 else 0))
                best_k, best_sse = None, None
                for k in range(lo_k, hi_k + 1):
                    if k >= end_k:
                        break
                    sse = pfx.sse_const(0, k) + pfx.sse_const(k, end_k)
                    if best_sse is None or sse < best_sse:
                        best_sse, best_k = sse, k
                if best_k is not None:
                    tau = onset_mid(best_k)
                    if confirmed(tau):
                        post = [(c_t[i], c_y[i]) for i in range(nc)
                                if c_t[i] >= tau]
                        elevated = sum(1 for (_, yy) in post
                                       if yy > L0 + thr)
                        recovered = any(yy < L0 + height - 0.8 * thr
                                        for (_, yy) in post[len(post) // 3:])
                        if elevated >= 3 and recovered:
                            return "spike_recovery", tau
                    elif height > max(0.10, 2.8 * sig_bin):
                        # a clear but unconfirmable spike near the end is
                        # not a change; a short elevated tail may be C
                        kk = best_k
                        pn, ps, qn, qs = counts_at(tau)
                        if qn < 7 or qs < 14.0:
                            r = unconfirmed_tail(kk)
                            if r[0] == "insufficient_data":
                                return r
                        return "no_change", None

    # ------------------------------------------------ persistent end change
    # Entry: the binned end level rose, OR the best point-level step
    # split has an effect that is large absolutely and vs its standard
    # error (catches small steps the bins dilute).
    k_s, sse_u = scan_step(pfx, nc, 6, 3)
    # Confirmation-constrained split: the unconstrained best split can
    # land on a late second stage whose post segment is too short to
    # confirm, hiding an earlier confirmable change.  Prefer the best
    # split whose geometry already satisfies the confirmation spans --
    # but only when it fits nearly as well as the unconstrained split
    # (a tail-only departure fits its own split far better) and its
    # effect is solid.
    stride = max(1, nc // 500)
    k_c, sse_c = -1, None
    for k in range(6, nc - 6, stride):
        if c_t[k - 1] - c_t[0] < 10.0:  # pre span
            continue
        if nc - k < 7 or c_t[-1] - c_t[k] < 14.0:  # post count/span
            continue
        sse = pfx.sse_const(0, k) + pfx.sse_const(k, nc)
        if sse_c is None or sse < sse_c:
            sse_c, k_c = sse, k
    if k_c > 0 and sse_u and sse_c <= 1.30 * sse_u:
        eff_c = pfx.seg_mean(k_c, nc) - pfx.seg_mean(0, k_c)
        se_c = sig_pt * math.sqrt(1.0 / k_c + 1.0 / (nc - k_c))
        if eff_c > max(0.12, 4.0 * se_c):
            k_s = k_c
    eff_s = pfx.seg_mean(k_s, nc) - pfx.seg_mean(0, k_s) if 0 < k_s < nc else 0.0
    se_s = sig_pt * math.sqrt(1.0 / max(1, k_s) + 1.0 / max(1, nc - k_s))
    enter_persistent = end_up > thr or \
        eff_s > max(0.055, 3.5 * se_s)
    if enter_persistent:
        tau_s = onset_mid(k_s)
        if confirmed(tau_s):
            # --- rise vs step: does the curve keep rising after the
            # midpoint of the total rise is crossed?
            mid_cut = L0 + 0.5 * end_up
            below = [i for i in range(nb) if by[i] < mid_cut]
            mid_i = (below[-1] + 1) if below else 0
            after_gain = L1 - by[min(mid_i + 2, nb - 1)]
            post_t = [c_t[i] for i in range(nc) if c_t[i] >= tau_s]
            post_y = [c_y[i] for i in range(nc) if c_t[i] >= tau_s]
            slope = robust_slope(post_t, post_y)
            span = post_t[-1] - post_t[0] if len(post_t) >= 2 else 0.0
            gain = slope * span
            third = max(1, len(post_y) // 3)
            seg_gain = median(post_y[-third:]) - median(post_y[:third])
            is_rise = after_gain > max(0.6 * thr, 0.15 * end_up) or \
                (gain > max(0.7 * thr, 0.30 * end_up) and slope > 0
                 and seg_gain > 0.1 * end_up)
            # gradual-change evidence: a hinge fits much better than
            # the best single step (a true step's jump defeats a hinge)
            hinge_ratio = 1.0
            if sse_u:
                _, sse_h, _ = scan_hinge(pfx, c_t, nc, 6, 3)
                best_h = sse_h
                if nc <= 700:
                    _, sse_p = scan_hinge_power(c_t, yc, 0.65)
                    best_h = min(best_h, sse_p)
                hinge_ratio = best_h / sse_u
                if hinge_ratio < 0.82:
                    is_rise = True
            if is_rise and hinge_ratio >= 0.65:
                # flat-tail veto: a step's plateau is flat through the
                # last 30% of the series; a (non-saturating) rise is not
                span_all = bt[-1] - bt[0] if nb >= 2 else 0.0
                j0 = next((i for i in range(nb)
                           if bt[i] >= bt[-1] - 0.3 * span_all), nb - 1)
                if L1 - by[j0] < max(0.4 * thr, 0.05 * end_up):
                    is_rise = False
            if is_rise:
                return "sustained_rise", rise_onset(
                    k_s, tau_s, eff_s, end_up, thr)
            return "step_stable", tau_s
        return unconfirmed_tail(k_s)

    # --------------------------------------- late tail departure (rule C)
    k_s, _ = scan_step(pfx, nc, 6, 2)
    if 6 <= k_s and nc - k_s <= 8:
        tau = onset_mid(k_s)
        pn, ps, qn, qs = counts_at(tau)
        if (qn < 7 or qs < 14.0) and tail_rule_c(k_s):
            return "insufficient_data", None

    return "no_change", None


# --------------------------------------------------------------------- IO

def solve_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.readline())
    label, onset = classify(data["timestamps"], data["values"])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        solve_file(in_path, out_dir / (in_path.stem + ".out"))


if __name__ == "__main__":
    main()
