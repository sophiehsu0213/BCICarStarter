"""
Alpha (eyes closed) detection for the hybrid car: eyes closed for alpha_hold_s (5 s) = STOP.

Every EVERY_S (0.25 s) the last WIN_S (2 s) of the alpha channels (default O1, O2) are
re-referenced, then the alpha value is computed per channel and averaged over the usable ones:

  metric "rel" (default): power 8-13 Hz / power (4-7 Hz + 14-30 Hz)   - relative, unitless
  metric "log"          : log10(power 8-13 Hz)                         - absolute

  ref "car" (default): common average reference over the usable EEG channels (removes what all
                       channels share, e.g. the 12/8 noise from a bad REF contact)
  ref "none"         : as recorded

Rule (AlphaDetector): value >= alpha_thr for alpha_hold_s -> "alpha_stop" (the controller disarms;
alpha never arms). Dips below alpha_thr shorter than alpha_dip_s (0.5 s) do not restart the count
(alpha waxes and wanes with the eyes closed: in the mock calibration one 0.25 s dip at 4.75 s cost a
stop). After a stop the value must stay below alpha_thr for alpha_reset_s (1 s, eyes open again)
before another stop can fire.

The same code runs offline (alpha_series / analyse_alpha) for calibration and for old recordings:
  python -m final.alpha final/recordings/shine_20261208_193440.npz
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.config import CYGNUS_CHANNELS  # noqa: E402
from final.ssvep import SSVEPClassifier  # noqa: E402

ALPHA_BAND = (8.0, 13.0)
FLANKS = ((4.0, 7.0), (14.0, 30.0))
WIN_S, EVERY_S = 2.0, 0.25
METRICS, REFS = ("rel", "log"), ("car", "none")
EEG_NAMES = set(CYGNUS_CHANNELS)


def band_powers(x: np.ndarray, fs: int) -> Tuple[np.ndarray, np.ndarray]:
    """x: (C, N) uV -> (alpha power, flank power) per channel (Hann window, periodogram)."""
    x = detrend(np.asarray(x, dtype=np.float64), axis=1, type="linear") * np.hanning(x.shape[1])
    p = np.abs(np.fft.rfft(x, axis=1)) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1.0 / fs)
    a = p[:, (f >= ALPHA_BAND[0]) & (f <= ALPHA_BAND[1])].sum(axis=1)
    fl = sum(p[:, (f >= lo) & (f <= hi)].sum(axis=1) for lo, hi in FLANKS)
    return a, fl


def values_of(x: np.ndarray, fs: int, metric: str) -> np.ndarray:
    a, fl = band_powers(x, fs)
    if metric == "log":
        return np.log10(a + 1e-12)
    return a / (fl + 1e-12)


def rereference(x: np.ndarray, eeg_rows: Sequence[int], valid: np.ndarray, ref: str) -> np.ndarray:
    """x: all rows; ref "car" subtracts the mean of the usable EEG rows from every row."""
    if ref != "car":
        return x
    rows = [r for r in eeg_rows if valid[r]]
    if len(rows) < 2:
        return x
    return x - x[rows].mean(axis=0, keepdims=True)


class AlphaDetector:
    """Online: feed the newest raw window (all channels) every update; returns "alpha_stop" or None."""

    def __init__(self, fs: int, ch_names: Sequence[str], hp: dict):
        self.fs = fs
        names = list(ch_names)
        self.enabled = bool(hp.get("alpha_enabled")) and hp.get("alpha_thr") is not None
        self.rows = [names.index(c) for c in hp.get("alpha_channels", ["O1", "O2"]) if c in names]
        self.eeg_rows = [i for i, c in enumerate(names) if c in EEG_NAMES]
        self.ref = hp.get("alpha_ref", "car")
        self.metric = hp.get("alpha_metric", "rel")
        self.thr = float(hp["alpha_thr"]) if hp.get("alpha_thr") is not None else float("nan")
        self.hold_s = float(hp.get("alpha_hold_s", 5.0))
        self.reset_s = float(hp.get("alpha_reset_s", 1.0))
        self.dip_s = float(hp.get("alpha_dip_s", 0.5))
        self.dip_since: Optional[int] = None
        self.n_win, self.n_every = int(WIN_S * fs), int(EVERY_S * fs)
        self.value = float("nan")
        self.run_start: Optional[int] = None
        self.run_s = 0.0
        self.ready = True                  # False after a stop until the eyes are open again
        self.below_since: Optional[int] = None
        self.last_calc = -10 ** 12

    def update(self, raw: np.ndarray, end: int) -> Optional[str]:
        """raw: (all channels, >= WIN_S) uV, newest sample `end`. Channels are checked for artifacts
        on the 2 s window itself (as alpha_series does offline)."""
        if not self.enabled or end - self.last_calc < self.n_every or raw.shape[1] < self.n_win:
            return None
        self.last_calc = end
        raw = raw[:, -self.n_win:]
        valid = np.zeros(raw.shape[0], dtype=bool)
        valid[self.eeg_rows] = SSVEPClassifier.valid_channels(raw[self.eeg_rows])
        rows = [r for r in self.rows if valid[r]]
        if not rows:                       # no usable alpha channel: no stop (and no run)
            self.value, self.run_start, self.run_s = float("nan"), None, 0.0
            return None
        x = rereference(raw, self.eeg_rows, valid, self.ref)
        self.value = float(np.mean(values_of(x[rows], self.fs, self.metric)))
        if self.value >= self.thr:
            self.below_since = self.dip_since = None
            if self.run_start is None:
                self.run_start = end
        else:
            self.dip_since = end if self.dip_since is None else self.dip_since
            if (end - self.dip_since) / self.fs >= self.dip_s:          # a real break: eyes open
                self.run_start = None
            if not self.ready:
                self.below_since = end if self.below_since is None else self.below_since
                if (end - self.below_since) / self.fs >= self.reset_s:
                    self.ready = True
        self.run_s = 0.0 if self.run_start is None else (end - self.run_start) / self.fs
        if self.ready and self.run_s >= self.hold_s and self.value >= self.thr:
            self.ready = False
            return "alpha_stop"
        return None

    def countdown(self) -> str:
        """Screen text: 閉眼 x.x / 5 秒."""
        return f"閉眼 {self.run_s:3.1f} / {self.hold_s:g} 秒" + ("" if self.ready else "（已停車，睜眼後可再用）")


# ----------------------------------------------------------------- offline
def alpha_series(data: np.ndarray, fs: int, names: Sequence[str], chans: Sequence[str], ref: str,
                 metric: str, step_s: float = EVERY_S):
    """Window ends (samples) and per-channel values (len(chans), T) over a whole recording, plus
    the per-window usable mask of those channels."""
    names = list(names)
    rows = [names.index(c) for c in chans]
    eeg_rows = [i for i, c in enumerate(names) if c in EEG_NAMES]
    n_win, step = int(WIN_S * fs), int(step_s * fs)
    ends, vals, oks = [], [], []
    for end in range(n_win, data.shape[1] + 1, step):
        x = data[:, end - n_win:end]
        valid = np.zeros(len(names), dtype=bool)
        valid[eeg_rows] = SSVEPClassifier.valid_channels(x[eeg_rows])
        y = rereference(x, eeg_rows, valid, ref)
        vals.append(values_of(y[rows], fs, metric))
        oks.append(valid[rows])
        ends.append(end - 1)
    return np.array(ends), np.array(vals).T, np.array(oks).T


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) (Mann-Whitney), 0.5 = no separation."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not pos.size or not neg.size:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.empty(allv.size)
    order = np.argsort(allv, kind="mergesort")
    ranks[order] = np.arange(1, allv.size + 1)
    for v in np.unique(allv):                      # average ranks of ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def segments(eps, closed=("eyes_closed",), opened=("eyes_open",)):
    """(closed [(s, e)], open [(s, e)], other [(kind, s, e)]) from epochs_of()."""
    c = [(s, e) for kind, lb, s, e in eps if kind in closed]
    o = [(s, e) for kind, lb, s, e in eps if kind in opened]
    other = [(kind + (":" + lb if lb else ""), s, e) for kind, lb, s, e in eps
             if kind not in closed + opened + ("end", "cue")]
    return c, o, other


def inside(ends: np.ndarray, segs, fs: int, full=True) -> np.ndarray:
    """Mask of windows lying inside the segments (full: the whole 2 s window, else its end)."""
    lead = int(WIN_S * fs) if full else 0
    m = np.zeros(ends.size, dtype=bool)
    for s, e in segs:
        m |= (ends - lead + 1 >= s) & (ends < e)
    return m


def simulate(ends: np.ndarray, value: np.ndarray, thr: float, fs: int, hold_s: float, reset_s: float = 1.0,
             dip_s: float = 0.5):
    """Replay the AlphaDetector rule on a value series: sample indices of the stops."""
    stops, run, ready, below, dip = [], None, True, None, None
    for end, v in zip(ends, value):
        up = bool(np.isfinite(v) and v >= thr)
        if up:
            below = dip = None
            run = end if run is None else run
        else:
            if not np.isfinite(v):
                run, dip = None, None
            else:
                dip = end if dip is None else dip
                if (end - dip) / fs >= dip_s:
                    run = None
            if not ready:
                below = end if below is None else below
                if (end - below) / fs >= reset_s:
                    ready = True
        if ready and up and run is not None and (end - run) / fs >= hold_s:
            ready = False
            stops.append(int(end))
    return stops


def choose_threshold(open_v: np.ndarray, closed_v: np.ndarray) -> float:
    """Between the two distributions, close to the top of eyes open (few false stops): the 99th
    percentile of eyes open plus 1/4 of the way up to the eyes-closed median (just the 99th
    percentile when the closed median is not above it)."""
    o99, c50 = float(np.percentile(open_v, 99)), float(np.median(closed_v))
    return o99 + 0.25 * (c50 - o99) if c50 > o99 else o99


def analyse_alpha(rec: dict, eps, hp: dict, hold_s: Optional[float] = None, verbose: bool = True,
                  candidates: Sequence[str] = ("O1", "O2", "Pz")) -> Dict:
    """Closed / open comparison per channel (raw and CAR, both metrics), choice of channels /
    reference / metric, alpha_thr, and a replay of the 5 s rule. Returns a report dict with
    "usable" and the hybrid keys to save."""
    fs, data, names = rec["fs"], rec["data"].astype(np.float64), list(rec["ch_names"])
    hold_s = float(hold_s if hold_s is not None else hp.get("alpha_hold_s", 5.0))
    closed, opened, other = segments(eps)
    out = {"closed_segments": len(closed), "open_segments": len(opened), "channels": {}}
    say = print if verbose else (lambda *a, **k: None)
    if not closed or not opened:
        say("  [Alpha] no eyes_closed / eyes_open phases in this recording")
        out.update(usable=False, reason="no eyes phases")
        return out
    eeg = [c for c in CYGNUS_CHANNELS if c in names]
    series = {}
    say(f"\n[Alpha] eyes closed {len(closed)} x {np.mean([e - s for s, e in closed]) / fs:.0f} s, "
        f"eyes open {len(opened)} x {np.mean([e - s for s, e in opened]) / fs:.0f} s; window {WIN_S:g} s every "
        f"{EVERY_S:g} s (whole window inside the phase)")
    say("  x = median alpha power (8-13 Hz) closed / open; AUC = P(closed window > open window) of the metric (rel / log)")
    say(f"  {'ch':<4} {'raw x':>6} {'raw AUC rel/log':>16} {'CAR x':>6} {'CAR AUC rel/log':>16}  usable")
    for ref in REFS:
        for metric in METRICS:
            series[(ref, metric)] = alpha_series(data, fs, names, eeg, ref, "log" if metric == "log" else "rel")
    ends = series[("car", "rel")][0]
    mc, mo = inside(ends, closed, fs), inside(ends, opened, fs)
    mx = ~inside(ends, closed, fs, full=False) & ~mc            # everything else (other phases, eyes open)
    for k, ch in enumerate(eeg):
        row, ok = {}, series[("none", "rel")][2][k]
        usable = float(ok[mc | mo].mean()) if (mc | mo).any() else 0.0
        c_ok, o_ok = mc & ok, mo & ok                          # only windows where this channel is usable
        for ref in REFS:
            _, v_rel, _ = series[(ref, "rel")]
            _, v_log, _ = series[(ref, "log")]
            pow_ratio = float(10 ** (np.median(v_log[k][c_ok]) - np.median(v_log[k][o_ok]))) \
                if c_ok.any() and o_ok.any() else float("nan")
            row[ref] = {"power_ratio": pow_ratio, "auc_rel": auc(v_rel[k][c_ok], v_rel[k][o_ok]),
                        "auc_log": auc(v_log[k][c_ok], v_log[k][o_ok])}
        row["usable_frac"] = usable
        out["channels"][ch] = row
        r, c = row["none"], row["car"]
        say(f"  {ch:<4} {r['power_ratio']:6.2f} {r['auc_rel']:7.2f} /{r['auc_log']:6.2f}  "
            f"{c['power_ratio']:6.2f} {c['auc_rel']:7.2f} /{c['auc_log']:6.2f}  {usable * 100:4.0f}%")
    say("  (x = median alpha power closed / open; usable = windows where the channel passes the artifact check)")
    # common part: how much of the alpha power is left after CAR (eyes closed, median of per-window ratios)
    for ch in ("O1", "O2", "Pz"):
        if ch in eeg:
            k = eeg.index(ch)
            m_ok = mc & series[("none", "rel")][2][k]
            if not m_ok.any():
                continue
            left = float(np.median(10 ** (series[("car", "log")][1][k][m_ok] - series[("none", "log")][1][k][m_ok])))
            out["channels"][ch]["car_left"] = left
            say(f"  {ch}: alpha power left after CAR (eyes closed, median per window) {left * 100:.1f}%")

    # choice: best combination of 1-2 usable candidate channels, reference and metric by AUC of the mean
    best = None
    cands = [c for c in candidates if c in eeg and out["channels"][c]["usable_frac"] >= 0.8]
    combos = [[c] for c in cands] + [[a, b] for i, a in enumerate(cands) for b in cands[i + 1:]]
    for ref in REFS:
        for metric in METRICS:
            _, vals, oks = series[(ref, metric)]
            for chs in combos:
                ks = [eeg.index(c) for c in chs]
                v = np.where(oks[ks], vals[ks], np.nan)
                with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
                    __import__("warnings").simplefilter("ignore", RuntimeWarning)
                    m = np.nanmean(v, axis=0)
                a = auc(m[mc], m[mo])
                key = (round(a, 2), len(chs))           # ties (within 0.01): two channels are more robust
                if np.isfinite(a) and (best is None or key > best[5]):
                    best = (a, ref, metric, chs, m, key)
    if best is None:
        say("  [Alpha] no usable O1 / O2 / Pz channel -> Alpha 不可用")
        out.update(usable=False, reason="no usable alpha channel")
        return out
    a, ref, metric, chs, m, _ = best
    thr = choose_threshold(m[mo & np.isfinite(m)], m[mc & np.isfinite(m)])
    stops = simulate(ends, m, thr, fs, hold_s, float(hp.get("alpha_reset_s", 1.0)), float(hp.get("alpha_dip_s", 0.5)))
    tail = int(WIN_S * fs) + int(1.0 * fs)
    hit = sum(1 for s, e in closed if any(s <= x < e + tail for x in stops))
    in_closed = lambda x: any(s <= x < e + tail for s, e in closed)  # noqa: E731
    false = [x for x in stops if not in_closed(x)]
    false_where = []
    for x in false:
        lab = next((k for k, s, e in other + [("eyes_open", s, e) for s, e in opened] if s <= x < e), "?")
        false_where.append(lab)
    other_s = (data.shape[1] - sum(e - s for s, e in closed)) / fs
    closed_s = float(np.mean([e - s for s, e in closed]) / fs)
    say(f"\n  chosen: channels {'+'.join(chs)}, reference {ref}, metric {metric}  (AUC {a:.2f})")
    o, c = m[mo & np.isfinite(m)], m[mc & np.isfinite(m)]
    say(f"  eyes open  : median {np.median(o):.3f}, 95% {np.percentile(o, 95):.3f}, 99% {np.percentile(o, 99):.3f}")
    say(f"  eyes closed: median {np.median(c):.3f}, 25% {np.percentile(c, 25):.3f}")
    say(f"  -> alpha_thr {thr:.3f}")
    a_other = auc(c, m[mx & np.isfinite(m)])
    say(f"  AUC eyes closed vs every other phase (looking at the screen, SSVEP, rest ...): {a_other:.2f}")
    out["auc_vs_other"] = a_other
    say(f"  replay ({hold_s:g} s rule): stops in eyes-closed phases {hit}/{len(closed)}"
        + (f"  (phases are {closed_s:.0f} s: a {hold_s:g} s run needs the value above the threshold from "
           f"~{max(0.0, closed_s - hold_s):.0f} s in)" if closed_s < hold_s + WIN_S else "")
        + f"; false stops elsewhere ({other_s:.0f} s incl. eyes open): {len(false)}"
        + (f" {false_where}" if false else ""))
    usable = a >= 0.8 and hit >= max(1, len(closed) - 1) and not false
    reason = [] if usable else ([f"AUC {a:.2f} < 0.8"] if a < 0.8 else []) + \
        ([f"stops {hit}/{len(closed)}"] if hit < max(1, len(closed) - 1) else []) + \
        ([f"{len(false)} false stops"] if false else [])
    say("  [OK] Alpha 可用" if usable else f"  [WARN] Alpha 不可用（{', '.join(reason)}）-> alpha 關閉")
    out.update(usable=usable, reason=", ".join(reason), auc=a, ref=ref, metric=metric, channels_chosen=chs,
               alpha_thr=thr, stops=hit, trials=len(closed), false_stops=len(false), false_where=false_where,
               open_median=float(np.median(o)), closed_median=float(np.median(c)))
    out["hybrid"] = {"alpha_enabled": bool(usable), "alpha_thr": round(float(thr), 4), "alpha_ref": ref,
                     "alpha_metric": metric, "alpha_channels": chs, "alpha_hold_s": hold_s}
    return out


def main():
    from final.calibrate import epochs_of, load_recording
    from final.config import DEFAULT_PROFILE
    p = argparse.ArgumentParser(description="Alpha (eyes closed / open) analysis of a recording")
    p.add_argument("recording")
    p.add_argument("--hold-s", type=float, default=None, help="Rule length to replay (default alpha_hold_s 5 s)")
    args = p.parse_args()
    rec = load_recording(Path(args.recording))
    analyse_alpha(rec, epochs_of(rec), DEFAULT_PROFILE["hybrid"], args.hold_s)


if __name__ == "__main__":
    main()
