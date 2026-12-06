"""
Hybrid backup controls: jaw clench (EMG) and blink combos (EOG on Fp1).

  clench  : the 2nd-largest per-channel RMS in the EMG band (30-200 Hz, 60 Hz
            harmonics notched) over the usable channels - i.e. at least two
            channels agree, so one noisy electrode cannot step the car - stays
            above clench_uv for clench_min_s
            -> one event, then the level must drop for clench_release_s before
            the next clench counts.
  blinks  : starter_car.BlinkDetector (reused unchanged) finds blink peaks on Fp1;
            blinks closer than combo_gap_s form a combo; the combo is closed once
            no further blink can still arrive, and reported as "blink<n>".
            Blinks near EMG activity (a clench smears into Fp1) are ignored.

The same HybridDetector runs online (HybridController) and offline (replay(),
used by hybrid_calibrate), so calibration measures exactly what the car does.
"""

import collections
import csv
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from starter_car import EDGE_GUARD_S, BlinkDetector   # teammate's detector, imported unchanged
from final.ssvep import Decider, SSVEPClassifier, baseline_vector

CLENCH_WIN_S = 1.0      # filter input (long enough for the 60 Hz notch transient to die out)
CLENCH_RMS_S = 0.1      # RMS over the newest 100 ms
BLINK_WIN_S = 1.5


class ClenchDetector:
    def __init__(self, fs: int, hp: dict, line_hz: float = 60.0):
        self.fs = fs
        lo, hi = hp["clench_band"]
        hi = min(hi, 0.45 * fs)
        sos = [butter(4, [lo, hi], btype="band", fs=fs, output="sos")]
        k = 1
        while k * line_hz < hi:
            if k * line_hz > lo:
                sos.append(tf2sos(*iirnotch(k * line_hz, 30.0, fs)))
            k += 1
        self.sos = np.vstack(sos)
        self.n_win, self.n_rms = int(CLENCH_WIN_S * fs), int(CLENCH_RMS_S * fs)
        self.thr = hp["clench_uv"]
        self.n_min = int(hp["clench_min_s"] * fs)
        self.n_release = int(hp["clench_release_s"] * fs)
        self.active_since: Optional[int] = None
        self.below_since: Optional[int] = None
        self.fired = False

    def envelope(self, x: np.ndarray) -> float:
        """x: (C, >= n_win) usable channels in uV -> 2nd-largest in-band RMS (uV)."""
        x = x[:, -self.n_win:]
        y = sosfilt(self.sos, x - x.mean(axis=1, keepdims=True), axis=1)[:, -self.n_rms:]
        rms = np.sort(np.sqrt(np.mean(y ** 2, axis=1)))
        return float(rms[-2] if rms.size >= 2 else rms[-1])

    def update(self, env: float, end: int) -> bool:
        """Feed one envelope value (newest sample index `end`); True once per clench."""
        if env >= self.thr:
            self.below_since = None
            if self.active_since is None:
                self.active_since = end
            if not self.fired and end - self.active_since >= self.n_min:
                self.fired = True
                return True
        elif self.active_since is not None:
            if self.below_since is None:
                self.below_since = end
            if end - self.below_since >= self.n_release:
                self.active_since, self.below_since, self.fired = None, None, False
        return False


class BlinkCombo:
    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.det = BlinkDetector(fs, hp["blink_uv"], hp.get("blink_polarity", 1))
        self.n_win = int(BLINK_WIN_S * fs)
        self.n_gap = int(hp["combo_gap_s"] * fs)
        # a blink is reported EDGE_GUARD_S after its peak (+ one update): only then is a combo complete
        self.n_close = int((hp["combo_gap_s"] + EDGE_GUARD_S + 0.1) * fs)
        self.blinks: List[int] = []

    def update(self, fp1: np.ndarray, end: int, suppressed: Callable[[int], bool]):
        """fp1: (1, >= n_win). Returns (accepted blinks [(sample, uV)], ignored blinks, finished combos [(n, last_sample)])."""
        new = self.det.update(fp1[:, -self.n_win:], end)
        kept, ignored, done = [], [], []
        for g, h in sorted(new):
            if suppressed(g):
                ignored.append((g, h))
                continue
            if self.blinks and g - self.blinks[-1] > self.n_gap:
                done.append((len(self.blinks), self.blinks[-1]))
                self.blinks = []
            self.blinks.append(g)
            kept.append((g, h))
        if self.blinks and end - self.blinks[-1] > self.n_close:
            done.append((len(self.blinks), self.blinks[-1]))
            self.blinks = []
        return kept, ignored, done


class HybridDetector:
    """All channels in, events out: [("clench", sample) / ("blink<n>", last blink sample)]."""

    def __init__(self, fs: int, ch_names: Sequence[str], hp: dict):
        self.fs, self.hp = fs, hp
        self.clench = ClenchDetector(fs, hp)
        self.combo = BlinkCombo(fs, hp)
        self.blink_row = list(ch_names).index(hp["blink_channel"])
        self.n_need = max(self.clench.n_win, self.combo.n_win)
        self.n_guard = int(hp["blink_guard_s"] * fs)
        self.emg_hist = collections.deque()          # (sample, env) of the last few seconds
        self.env = 0.0
        self.valid = np.ones(len(ch_names), dtype=bool)

    def _near_emg(self, g: int) -> bool:
        level = self.hp["blink_guard_level"] * self.clench.thr
        return any(abs(s - g) <= self.n_guard + self.clench.n_rms and e >= level for s, e in self.emg_hist)

    def process(self, raw: np.ndarray, end: int):
        """raw: (all channels, >= n_need) uV, newest sample index `end`.
        Returns (events, info) with info = blinks accepted / ignored for display and logs."""
        raw = raw[:, -self.n_need:]
        self.valid = SSVEPClassifier.valid_channels(raw[:, -self.clench.n_win:])
        events = []
        if self.valid.any():
            self.env = self.clench.envelope(raw[self.valid])
            if self.clench.update(self.env, end):
                events.append(("clench", end))
        self.emg_hist.append((end, self.env))
        while self.emg_hist and self.emg_hist[0][0] < end - 3 * self.fs:
            self.emg_hist.popleft()
        kept, ignored, done = self.combo.update(raw[[self.blink_row]], end, self._near_emg)
        events += [(f"blink{n}", last) for n, last in done]
        return events, {"blinks": kept, "ignored": ignored}


def replay(data: np.ndarray, fs: int, ch_names: Sequence[str], hp: dict, step_s: Optional[float] = None):
    """Run the online detector over a recording. Returns (events, env_samples, env_values, blinks)."""
    det = HybridDetector(fs, ch_names, hp)
    step = int((step_s or hp["update_s"]) * fs)
    events, ends, envs, blinks = [], [], [], []
    for end in range(det.n_need, data.shape[1] + 1, step):
        ev, info = det.process(data[:, end - det.n_need:end], end - 1)
        events += ev
        blinks += info["blinks"]
        ends.append(end - 1)
        envs.append(det.env)
    return events, np.array(ends), np.array(envs), blinks


class HybridController(threading.Thread):
    """EEG -> hybrid events (and optionally SSVEP turns) -> steps."""

    def __init__(self, src, prof: dict, driver, log_path: Path, turns: str = "blink"):
        super().__init__(daemon=True)
        self.src, self.prof, self.driver = src, prof, driver
        self.hp = prof["hybrid"]
        self.turns = turns
        self.det = HybridDetector(src.fs, src.ch_names, self.hp)
        self.actions: Dict[str, str] = {k: v for k, v in self.hp["actions"].items() if v}
        self.ssvep = None
        if turns == "ssvep":                      # mode B: left/right by SSVEP, forward by clench
            labels = [lb for lb in ("left", "right") if lb in prof["freqs"]]
            self.ssvep_labels = labels
            self.ssvep_idx = src.channel_index(prof["channels"])
            self.ssvep = SSVEPClassifier(src.fs, [prof["freqs"][lb] for lb in labels], prof["harmonics"],
                                         prof["window_s"], prof["fbcca"])
            self.decider = Decider(labels, prof["score_threshold"], prof["margin"], prof["votes"],
                                   baseline_vector(prof, labels))
            self.ssvep_scores = np.zeros(len(labels))
            self.actions = {k: v for k, v in self.actions.items() if not k.startswith("blink")}
        self.n_need = max(self.det.n_need, self.ssvep.n_need if self.ssvep else 0)   # samples per update
        self.armed = False
        self.running = True
        self.last_event, self.last_event_t = "", 0.0
        self.last_blink_t = 0.0
        self.history: List[dict] = []             # every decided action (for tests / display)
        self.lock = threading.Lock()
        self.log_f = open(log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        self.log.writerow(["time", "sample", "clench_env", "clench_thr", "valid_ch", "blink_peak",
                           "combo_blinks", "event", "action", "armed", "executed"] +
                          ([f"adj_{lb}" for lb in self.ssvep_labels] if self.ssvep else []))

    def run(self):
        period = self.hp["update_s"]
        ssvep_every = max(1, int(round(self.prof["update_s"] / period)))
        k = 0
        next_t = time.time()
        while self.running:
            next_t += period
            raw, end = self.src.latest(self.n_need)
            if raw is not None:
                self.step(raw, end, k % ssvep_every == 0)
                k += 1
            time.sleep(max(0.0, next_t - time.time()))

    def _blocked(self) -> bool:
        return self.driver.busy or time.time() - self.driver.last_done < self.prof["refractory_s"]

    def act(self, event: str, sample: int) -> Tuple[str, bool]:
        label = self.actions.get(event, "")
        executed = False
        if label and self.armed and not self._blocked():
            executed = self.driver.execute(label)
        with self.lock:
            self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                 "event": event, "label": label, "executed": executed})
        self.last_event = f"{event} -> {label.upper() if label else '(no action)'}" + \
                          ("" if executed or not label else ("  [not armed]" if not self.armed else "  [busy]"))
        self.last_event_t = time.time()
        return label, executed

    def step(self, raw: np.ndarray, end: int, do_ssvep: bool):
        events, info = self.det.process(raw, end)
        if info["blinks"]:
            self.last_blink_t = time.time()
        rows = []
        for ev, s in events:
            label, ex = self.act(ev, s)
            rows.append((ev, label, ex))
        if self.ssvep is not None and do_ssvep:
            scores, _ = self.ssvep.scores(raw[self.ssvep_idx])
            if scores is not None:
                self.ssvep_scores = self.decider.adjust(scores)
            if self._blocked() or not self.armed or self.det.clench.active_since is not None:
                self.decider.reset()            # no turns while stepping or clenching (EMG in O1/O2)
            else:
                dec = self.decider.update(scores)
                if dec:
                    ex = self.driver.execute(dec)
                    with self.lock:
                        self.history.append({"t": time.time(), "sample": end, "end": end, "event": "ssvep",
                                             "label": dec, "executed": ex})
                    self.last_event, self.last_event_t = f"ssvep -> {dec.upper()}", time.time()
                    rows.append(("ssvep", dec, ex))
        extra = [f"{v:.4f}" for v in self.ssvep_scores] if self.ssvep is not None else []
        for ev, label, ex in rows or [("", "", False)]:
            self.log.writerow([f"{time.time():.3f}", end, f"{self.det.env:.2f}", self.hp["clench_uv"],
                               int(self.det.valid.sum()), f"{self.det.combo.det.last_peak_uv:.1f}",
                               len(self.det.combo.blinks), ev, label, int(self.armed), int(ex)] + extra)

    def close(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)
        self.log_f.close()
