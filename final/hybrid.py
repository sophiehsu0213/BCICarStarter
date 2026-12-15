"""
Hybrid controls: jaw clench (EMG) combos, optionally blink combos (EOG on Fp1).

Default (profile hybrid.turns_by = "clench", 12/11): clench once = FORWARD, twice =
LEFT, three times = RIGHT, hold >= pause_hold_s = pause / resume; blinks are ignored.
turns_by = "blink" keeps the older mapping (clench = FORWARD, blink twice / three times).

  clench  : the 2nd-largest per-channel RMS in the EMG band (30-200 Hz, 60 Hz
            harmonics notched) over the usable channels - i.e. at least two
            channels agree, so one noisy electrode cannot step the car - stays
            above clench_uv for clench_min_s
            -> one event, then the level must drop for clench_release_s before
            the next clench counts. With pause_hold_s set (default 1.5 s), a clench
            held that long is the pause gesture ("clench_hold": toggles armed, no
            step) and an ordinary clench fires on release instead.
  combos  : (turns_by "clench") clenches with a relax gap < clench_combo_gap_s form a
            combo "clench<n>", sent at once at the largest mapped count (3), else
            once the gap has passed (see ClenchCombo).
  blinks  : starter_car.BlinkDetector (reused unchanged) finds blink peaks on Fp1;
            blinks closer than combo_gap_s form a combo; the combo is closed once
            no further blink can still arrive - or at once when it reaches the
            largest mapped count (3) - and reported as "blink<n>" (see BlinkCombo).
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
from final.alpha import AlphaDetector
from final.car_link import AutoRearm
from final.ssvep import Decider, SSVEPClassifier, baseline_vector

CLENCH_WIN_S = 1.0      # filter input (long enough for the 60 Hz notch transient to die out)
CLENCH_RMS_S = 0.1      # RMS over the newest 100 ms
BLINK_WIN_S = 1.5


class ClenchDetector:
    def __init__(self, fs: int, hp: dict, line_hz: float = 60.0, on_release: bool = False):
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
        self.n_hold = int(float(hp.get("pause_hold_s") or 0.0) * fs)    # 0 = no pause gesture
        # fire on release: needed to tell a clench from a hold, and to count clench combos
        self.on_release = bool(self.n_hold) or on_release
        self.last_hit: Optional[Tuple[int, int]] = None   # (start, drop) sample of the last "clench"
        self.active_since: Optional[int] = None
        self.below_since: Optional[int] = None
        self.fired = False
        self.last_end = 0

    def envelope(self, x: np.ndarray) -> float:
        """x: (C, >= n_win) usable channels in uV -> 2nd-largest in-band RMS (uV)."""
        x = x[:, -self.n_win:]
        y = sosfilt(self.sos, x - x.mean(axis=1, keepdims=True), axis=1)[:, -self.n_rms:]
        rms = np.sort(np.sqrt(np.mean(y ** 2, axis=1)))
        return float(rms[-2] if rms.size >= 2 else rms[-1])

    def update(self, env: float, end: int) -> Optional[str]:
        """
        Feed one envelope value (newest sample index `end`). Returns "clench" once per clench,
        "clench_hold" once per hold of >= pause_hold_s (the pause gesture), else None.
        Without a pause gesture a clench fires as soon as it lasted clench_min_s. With one, a
        clench can only be told from a hold when it ends, so it fires on release (level below
        the threshold for clench_release_s); a hold never also fires "clench".
        """
        self.last_end = end
        if env >= self.thr:
            self.below_since = None
            if self.active_since is None:
                self.active_since = end
            dur = end - self.active_since
            if self.on_release:
                if self.n_hold and not self.fired and dur >= self.n_hold:
                    self.fired = True
                    return "clench_hold"
            elif not self.fired and dur >= self.n_min:
                self.fired = True
                return "clench"
        elif self.active_since is not None:
            if self.below_since is None:
                self.below_since = end
            if end - self.below_since >= self.n_release:
                long_enough = self.below_since - self.active_since >= self.n_min
                fire = self.on_release and not self.fired and long_enough
                if fire:
                    self.last_hit = (self.active_since, self.below_since)
                self.active_since, self.below_since, self.fired = None, None, False
                if fire:
                    return "clench"
        return None

    def hold_s(self, fs: int) -> float:
        """Seconds the current clench has lasted (0 when none)."""
        return 0.0 if self.active_since is None or self.below_since is not None \
            else (self.last_end - self.active_since) / fs


def turns_by(hp: dict) -> str:
    """"clench" (default: clench x2 / x3 turn, blinks ignored) or "blink" (blink combos turn)."""
    return "blink" if hp.get("turns_by", "clench") == "blink" else "clench"


def max_clench_combo(hp: dict) -> int:
    """Largest clench count with an action ("clench3": "right" -> 3); 1 = single clench only."""
    ns = [int(k[6:]) for k, v in hp.get("actions", {}).items() if v and k.startswith("clench") and k[6:].isdigit()]
    return max(ns, default=1)


def clench_name(n: int) -> str:
    return "clench" if n == 1 else f"clench{n}"


class ClenchCombo:
    """Clench events -> combos (turns_by = "clench"): clench once = "clench", twice = "clench2", ...

    Clenches whose relax gap (release of one -> start of the next) is below clench_combo_gap_s
    form one combo. A combo is sent at once when it reaches the largest mapped count (3);
    otherwise once the gap has passed with no new clench under way - so a single clench
    waits clench_combo_gap_s after its release. A hold (pause gesture) cancels the open
    combo and only toggles pause. Clenches that start within clench_combo_gap_s of a full
    combo (a 4th, 5th ...) are reported as "clench_extra" (no action; the screen warns): a
    single clench has an action, so it cannot be told from a new combo that came too soon.
    The operator therefore pauses >= clench_combo_gap_s between any two commands.
    """

    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.n_gap = int(float(hp.get("clench_combo_gap_s", 0.8)) * fs)
        self.max_n = max_clench_combo(hp)
        self.hits: List[Tuple[int, int]] = []      # (start, drop) of the clenches in the open combo
        self.chained = False                       # this combo began right after a full combo
        self.last_full: Optional[int] = None       # drop of the last clench of the latest full / extra combo
        self.cancelled_t = -1                      # sample of the last combo cancelled by a hold

    def _close(self, end: int, done: list):
        n = len(self.hits)
        name = "clench_extra" if self.chained else clench_name(n)
        if self.chained:
            self.last_full = self.hits[-1][1]
        done.append((name, end))
        self.hits, self.chained = [], False

    def update(self, ev: Optional[str], end: int, det: ClenchDetector) -> list:
        """ev: the ClenchDetector event of this update (or None). Returns [(event, sample)]."""
        done = []
        if ev == "clench_hold":
            if self.hits:
                self.cancelled_t = end
            self.hits, self.chained = [], False
            done.append(("clench_hold", end))
            return done
        if ev == "clench" and det.last_hit is not None:
            start, drop = det.last_hit
            if self.hits and start - self.hits[-1][1] > self.n_gap:
                self._close(end, done)
            if not self.hits:
                self.chained = self.last_full is not None and start - self.last_full <= self.n_gap
            self.hits.append((start, drop))
            if not self.chained and len(self.hits) >= self.max_n:     # largest command: send now
                self.last_full = drop
                done.append((clench_name(len(self.hits)), end))
                self.hits = []
                return done
        if self.hits:
            last_drop = self.hits[-1][1]
            next_started = det.active_since is not None and det.active_since - last_drop <= self.n_gap
            if not next_started and end - last_drop > self.n_gap:
                self._close(end, done)
        return done


def active_actions(hp: dict, turns: str = "blink") -> Dict[str, str]:
    """Event -> label in use. turns "ssvep" (mode B): only the single clench (SSVEP turns);
    otherwise turns_by "clench" drops the blink events, turns_by "blink" the clench combos."""
    acts = {k: v for k, v in hp.get("actions", {}).items() if v}
    combo = lambda k: k.startswith("clench") and k[6:].isdigit()     # noqa: E731  clench2, clench3 ...
    if turns == "ssvep":
        return {k: v for k, v in acts.items() if not k.startswith("blink") and not combo(k)}
    if turns_by(hp) == "clench":
        return {k: v for k, v in acts.items() if not k.startswith("blink")}
    return {k: v for k, v in acts.items() if not combo(k)}


def max_combo(hp: dict) -> int:
    """Largest blink count that has an action ("blink3": "right" -> 3); 0 = none."""
    ns = [int(k[5:]) for k, v in hp.get("actions", {}).items() if v and k.startswith("blink") and k[5:].isdigit()]
    return max(ns, default=0)


class BlinkCombo:
    """Blink peaks -> combos.

    A combo ends when no further blink can arrive within combo_gap_s, or at once
    when it reaches the largest mapped count (max_n, normally 3): commands given
    back to back cannot merge into one unmapped combo (e.g. 3 x triple -> blink9).
    After an early close, blinks within combo_lock_s are dropped. A combo that
    follows a max-size combo without a pause and has no action of its own (the
    operator blinked 4 times) is reported as "blink_extra" so the screen can warn.
    """

    def __init__(self, fs: int, hp: dict):
        self.fs = fs
        self.det = BlinkDetector(fs, hp["blink_uv"], hp.get("blink_polarity", 1))
        self.n_win = int(BLINK_WIN_S * fs)
        self.n_gap = int(hp["combo_gap_s"] * fs)
        # a blink is reported EDGE_GUARD_S after its peak (+ one update): only then is a combo complete
        self.n_close = int((hp["combo_gap_s"] + EDGE_GUARD_S + 0.1) * fs)
        self.max_n = max_combo(hp)
        self.mapped = {int(k[5:]) for k, v in hp.get("actions", {}).items()
                       if v and k.startswith("blink") and k[5:].isdigit()}
        self.n_lock = int(hp.get("combo_lock_s", 0.25) * fs)
        self.lock_until = -1               # sample index: blinks up to here are dropped
        self.last_full = None              # last blink of the latest max-size combo
        self.chained = False               # current combo began right after a max-size combo
        self.blinks: List[int] = []

    def _close(self, done: list):
        n = len(self.blinks)
        name = "blink_extra" if self.chained and n not in self.mapped else f"blink{n}"
        done.append((name, self.blinks[-1]))
        self.blinks, self.chained = [], False

    def update(self, fp1: np.ndarray, end: int, suppressed: Callable[[int], bool]):
        """fp1: (1, >= n_win). Returns (accepted blinks [(sample, uV)], ignored blinks,
        finished combos [(event name, last_sample)])."""
        new = self.det.update(fp1[:, -self.n_win:], end)
        kept, ignored, done = [], [], []
        for g, h in sorted(new):
            if suppressed(g):
                ignored.append((g, h))
                continue
            if g <= self.lock_until:                                # right after a 3-blink command
                ignored.append((g, h))
                done.append(("blink_extra", g))
                continue
            if self.blinks and g - self.blinks[-1] > self.n_gap:
                self._close(done)
            if not self.blinks:
                self.chained = self.last_full is not None and g - self.last_full <= self.n_gap
            self.blinks.append(g)
            kept.append((g, h))
            if self.max_n and len(self.blinks) >= self.max_n:      # largest command: send now
                self.last_full = g
                self.lock_until = g + self.n_lock
                self._close(done)
        if self.blinks and end - self.blinks[-1] > self.n_close:
            self._close(done)
        return kept, ignored, done


class HybridDetector:
    """All channels in, events out: [("clench" / "clench<n>" / "clench_hold" / "blink<n>", sample)].

    clench_combos (default: profile turns_by == "clench"): clenches are counted into combos
    (ClenchCombo) and blink events are dropped. Otherwise single clenches and blink combos.
    """

    def __init__(self, fs: int, ch_names: Sequence[str], hp: dict, clench_combos: Optional[bool] = None):
        self.fs, self.hp = fs, hp
        if clench_combos is None:
            clench_combos = turns_by(hp) == "clench"
        self.clench = ClenchDetector(fs, hp, on_release=clench_combos)
        self.ccombo = ClenchCombo(fs, hp) if clench_combos else None
        self.combo = BlinkCombo(fs, hp)
        self.blink_row = list(ch_names).index(hp["blink_channel"])
        self.alpha = AlphaDetector(fs, ch_names, hp)        # eyes closed alpha_hold_s -> "alpha_stop"
        self.n_need = max(self.clench.n_win, self.combo.n_win, self.alpha.n_win if self.alpha.enabled else 0)
        self.n_guard = int(hp["blink_guard_s"] * fs)
        self.emg_hist = collections.deque()          # (sample, env) of the last few seconds
        self.env = 0.0
        self.valid = np.ones(len(ch_names), dtype=bool)
        self.ignore_before = -1                      # sample: clenches / blinks that began earlier are dropped

    def reset_combos(self, sample: int):
        """After a lost car link: forget the open combos; anything that began before `sample`
        (a clench held across the reconnect, blinks) never becomes a command."""
        self.ignore_before = sample
        if self.ccombo is not None:
            self.ccombo.hits, self.ccombo.chained, self.ccombo.last_full = [], False, None
        self.combo.blinks, self.combo.chained, self.combo.last_full = [], False, None
        self.combo.lock_until = max(self.combo.lock_until, sample)

    def _near_emg(self, g: int) -> bool:
        level = self.hp["blink_guard_level"] * self.clench.thr
        return any(abs(s - g) <= self.n_guard + self.clench.n_rms and e >= level for s, e in self.emg_hist)

    def process(self, raw: np.ndarray, end: int):
        """raw: (all channels, >= n_need) uV, newest sample index `end`.
        Returns (events, info) with info = blinks accepted / ignored for display and logs."""
        raw = raw[:, -self.n_need:]
        self.valid = SSVEPClassifier.valid_channels(raw[:, -self.clench.n_win:])
        events = []
        ev = None
        if self.valid.any():
            self.env = self.clench.envelope(raw[self.valid])
            ev = self.clench.update(self.env, end)
        if ev and self.ignore_before >= 0:
            c = self.clench
            start = c.active_since if c.active_since is not None else (c.last_hit[0] if c.last_hit else end)
            if start < self.ignore_before:
                ev = None
        if self.ccombo is not None:
            events += self.ccombo.update(ev, end, self.clench)
        elif ev:
            events.append((ev, end))
        self.emg_hist.append((end, self.env))
        while self.emg_hist and self.emg_hist[0][0] < end - 3 * self.fs:
            self.emg_hist.popleft()
        kept, ignored, done = self.combo.update(raw[[self.blink_row]], end, self._near_emg)
        if self.ccombo is None:
            events += done
        a = self.alpha.update(raw, end)
        if a:
            events.append((a, end))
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
        self.det = HybridDetector(src.fs, src.ch_names, self.hp, clench_combos=(turns != "ssvep" and
                                                                               turns_by(self.hp) == "clench"))
        self.actions: Dict[str, str] = active_actions(self.hp, turns)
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
        self.n_need = max(self.det.n_need, self.ssvep.n_need if self.ssvep else 0)   # samples per update
        self.armed = False
        self.running = True
        self.last_event, self.last_event_t = "", 0.0
        self.last_blink_t = 0.0
        self.history: List[dict] = []             # every decided action (for tests / display)
        self.pending = collections.deque(maxlen=2)  # (event, label, sample, t) blocked by the previous step
        self.extra_t = 0.0                        # time of the last "blink_extra" / "clench_extra" warning
        self.mock_event = ""                      # set by the UI when a mock key is pressed (logged once)
        self.car_event = ""                       # car link lost / reconnected (logged once)
        self.can_arm: Callable[[], bool] = lambda: True   # e.g. "the car link is up"
        self.rearm = AutoRearm(True, float(self.hp.get("rearm_hold_s", 1.0)))   # .enabled = not --no-auto-rearm
        self.dropped = 0                          # events dropped while the link was down / just back
        self.n_alpha_stops = 0                    # eyes-closed stops (the car program beeps on each)
        self.lock = threading.Lock()
        self.log_f = open(log_path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_f)
        self.log.writerow(["time", "sample", "clench_env", "clench_thr", "valid_ch", "blink_peak",
                           "combo_count", "event", "action", "armed", "executed"] +
                          ([f"adj_{lb}" for lb in self.ssvep_labels] if self.ssvep else []) +
                          ["mock_gaze", "mock_event", "car_event", "alpha_val", "alpha_thr", "alpha_run_s"])

    def set_armed(self, on: bool, why: str = "", auto: bool = False) -> bool:
        """Arm / disarm (SPACE, the clench-hold pause gesture, a lost car link). Disarming stops the
        car at once and drops queued commands; arming is refused while can_arm() is False.
        A manual change (not auto) cancels a pending automatic re-arm."""
        if not auto:
            self.rearm.cancel()
        if on and not self.can_arm():
            self.last_event, self.last_event_t = "CAR OFFLINE - CANNOT ARM", time.time()
            return False
        self.armed = on
        if not on:
            self.pending.clear()
            self.driver.stop()
        if why:
            self.last_event, self.last_event_t = why, time.time()
        return True

    def link_lost(self, reason: str):
        """CarLink.on_lost callback: remember ARMED, disarm, drop queued commands, log the time."""
        self.rearm.lost(self.armed)
        self.set_armed(False, auto=True)
        self.car_event = f"lost: {reason}"

    def link_back(self, port: str):
        """CarLink.on_reconnect callback (the STOP was echoed): clear everything counted so far;
        re-arm rearm_hold_s later if the program was ARMED when the link was lost."""
        self._clear_after_link()
        self.car_event = f"reconnected {port}"
        self.rearm.back(self._auto_arm)

    def _clear_after_link(self):
        self.pending.clear()
        self.det.reset_combos(self.src.n_total - 1)
        if self.ssvep is not None:
            self.decider.reset()

    def _auto_arm(self) -> bool:
        self._clear_after_link()                  # anything counted during the hold is dropped too
        ok = self.set_armed(True, "LINK BACK -> AUTO ARMED", auto=True)
        self.car_event = "auto_rearm" if ok else "auto_rearm refused"
        return ok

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
        if event == "alpha_stop":                 # eyes closed alpha_hold_s: stop only, never arms
            self.n_alpha_stops += 1
            was = self.armed
            if was:
                self.set_armed(False, f"EYES CLOSED {self.det.alpha.hold_s:g} s (ALPHA) -> STOPPED")
            else:
                self.rearm.cancel()
                self.last_event, self.last_event_t = "alpha_stop (already stopped)", time.time()
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event, "label": "stop" if was else "", "executed": False})
            return ("stop" if was else ""), False
        if self.rearm.blocked():                  # link down or just back: never a command, never a pause
            self.dropped += 1
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event + ":dropped", "label": "", "executed": False})
            self.last_event, self.last_event_t = f"{event} ignored (car link)", time.time()
            return "", False
        if event == "clench_hold":              # pause gesture: toggle armed, never a step
            label = "resume" if not self.armed else "pause"
            ok = self.set_armed(not self.armed, "CLENCH HOLD -> " + ("PAUSED" if label == "pause" else "ARMED"))
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                     "event": event, "label": label if ok else "", "executed": False})
            return (label if ok else ""), False
        label = self.actions.get(event, "")
        executed = queued = False
        if label and self.armed:
            if self._blocked():                 # previous step still running: send this one right after it
                self.pending.append((event, label, sample, time.time()))
                queued = True
            else:
                executed = self.driver.execute(label)
        if event in ("blink_extra", "clench_extra"):
            self.extra_t = time.time()
        with self.lock:
            self.history.append({"t": time.time(), "sample": sample, "end": self.src.n_total - 1,
                                 "event": event, "label": label, "executed": executed})
        self.last_event = f"{event} -> {label.upper() if label else '(no action)'}" + \
                          ("" if executed or not label else ("  [not armed]" if not self.armed else
                                                            ("  [queued]" if queued else "  [busy]")))
        self.last_event_t = time.time()
        return label, executed

    def flush_pending(self, end: int) -> list:
        """Send a queued command once the previous step is done (dropped after queue_s or when disarmed)."""
        rows = []
        while self.pending:
            event, label, sample, t = self.pending[0]
            if not self.armed or time.time() - t > self.hp.get("queue_s", 1.5):
                self.pending.popleft()
                continue
            if self._blocked():
                break
            self.pending.popleft()
            ex = self.driver.execute(label)
            with self.lock:
                self.history.append({"t": time.time(), "sample": sample, "end": end,
                                     "event": event + ":queued", "label": label, "executed": ex})
            self.last_event, self.last_event_t = f"{event} -> {label.upper()}", time.time()
            rows.append((event + ":queued", label, ex))
            break
        return rows

    def mock_gaze(self) -> str:
        if not getattr(self.src, "mock", False):
            return ""
        f = getattr(self.src, "mock_freq", None)
        return next((lb for lb, v in self.prof["freqs"].items() if f is not None and v == f), "none")

    def step(self, raw: np.ndarray, end: int, do_ssvep: bool):
        events, info = self.det.process(raw, end)
        if info["blinks"]:
            self.last_blink_t = time.time()
        rows = self.flush_pending(end)
        for ev, s in events:
            label, ex = self.act(ev, s)
            rows.append((ev, label, ex))
        if self.ssvep is not None and do_ssvep:
            scores, _ = self.ssvep.scores(raw[self.ssvep_idx])
            if scores is not None:
                self.ssvep_scores = self.decider.adjust(scores)
            if self._blocked() or not self.armed or self.det.clench.active_since is not None \
                    or self.rearm.blocked():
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
        al = self.det.alpha
        extra += [self.mock_gaze(), self.mock_event, self.car_event,
                  f"{al.value:.4f}" if al.enabled else "", f"{al.thr:.4f}" if al.enabled else "",
                  f"{al.run_s:.2f}" if al.enabled else ""]
        self.mock_event = self.car_event = ""
        for ev, label, ex in rows or [("", "", False)]:
            self.log.writerow([f"{time.time():.3f}", end, f"{self.det.env:.2f}", self.hp["clench_uv"],
                               int(self.det.valid.sum()), f"{self.det.combo.det.last_peak_uv:.1f}",
                               len(self.det.ccombo.hits) if self.det.ccombo else len(self.det.combo.blinks),
                               ev, label, int(self.armed), int(ex)] + extra)

    def close(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)
        self.log_f.close()
