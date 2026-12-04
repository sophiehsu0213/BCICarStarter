"""
====================================================================
BCI Mind-Controlled Car Experiment - Eye-Blink Controller
====================================================================
Paradigm: Voluntary eye blinks (EOG bio-switch) on the frontal lead Fp1
          drive the car.  連續眨兩下眼 = 開車 / 停車

  STOP    --( DOUBLE blink )-->  FORWARD
  FORWARD --( DOUBLE blink )-->  STOP

Design notes:
  - A natural single blink never changes the state, so the car neither
    starts by accident while parked (3 s hold) nor stops early on the way.
  - A refractory lockout after every state change stops a triple blink
    from flipping the car straight back.
  - Saturated or flat signals (loose electrode, lost stream) force STOP.

Calibration (recording 1101_110159-S.csv, Cygnus, 1000 Hz):
  - Channel order: Fp1, Fp2, T7, T8, O1, O2, Fz, Pz  -> Fp1 = index 0
  - Fp1 blinks are POSITIVE peaks of ~120-190 uV, 120-200 ms wide;
    background stays below ~45 uV -> threshold 80 uV.
  - Fp2 / T7 / T8 were railed at 375000 uV (not connected) -> Fp1 only.

Signal pipeline (custom_bci_controller):
  1. Use Fp1 alone. If that window is swamped by common-mode noise (loose
     ear clip / cable sway hits every channel equally), fall back to
     Fp1 - mean(O1, O2, Pz), which cancels it.
  2. Remove the DC offset / slow drift (linear detrend) and low-pass (< 15 Hz).
  3. Peak detection: height >= threshold, plausible blink width
     (40-400 ms), below the artifact ceiling. Bad windows are skipped;
     only a bad signal lasting > 1 s brakes the car.
  4. Each blink is time-stamped with a global sample index so the same
     blink seen in several overlapping 1 s windows is counted once.
  5. State machine above turns blink counts into '1' (GO) / '0' (STOP).

Robot Car Command Mapping:
  - '0' : STOP
  - '1' : FORWARD
  - '2' : BACKWARD
  - '3' : LEFT
  - '4' : RIGHT

Usage:
  1. Offline simulation (scripted synthetic blinks, no hardware):
     python starter_car.py --mock-car --mock-eeg
  2. Physical hardware (auto-detects Bluetooth port & LSL EEG stream):
     python starter_car.py
  3. Tuning:
     python starter_car.py --blink-threshold 100 --combo-window 1.0
     python starter_car.py --invert-blink     # if your blinks show as negative peaks
  4. Check the detector on a recorded Cygnus CSV:
     python replay_csv.py ..\\1120EEG\\1101_110159-S.csv
====================================================================
"""

import argparse
import time
from collections import deque
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import butter, detrend, filtfilt, find_peaks

# Import core communication modules
from core import CarController, LSLReceiver


# ===================================================
# [Student Algorithm Zone] Tunable parameters
# ====================================================================

BLINK_CHANNELS = (0,)        # Fp1 in the Cygnus stream order (Fp1, Fp2, T7, T8, O1, O2, Fz, Pz)
REF_CHANNELS = ()            # Fp1 only. Optional common-mode fallback: (4, 5, 7) = O1, O2, Pz
                             # (enable with --ref-channels 4,5,7 if the ear clip is noisy)
BLINK_THRESHOLD_UV = 80.0    # Minimum blink peak height above baseline (uV). Tune per subject!
ARTIFACT_UV = 1500.0         # Filtered signal larger than this = motion / loose-contact artifact
COMMON_MODE_UV = 100.0       # If O1/O2/Pz swing more than this ...
COMMON_MODE_CORR = 0.8       # ... in step with Fp1, it's common-mode noise -> use Fp1 - refs
FLAT_STD_UV = 0.1            # Std below this means a flat (dead / railed) signal
BAD_SIGNAL_STOP_S = 1.0      # Force STOP only if the signal stays bad this long (brief spikes are ignored)
LOWPASS_HZ = 15.0            # Blinks live below ~10 Hz; removes line noise & EMG
BLINK_WIDTH_S = (0.04, 0.40) # Allowed peak width at half prominence (seconds)
MIN_BLINK_GAP_S = 0.15       # Two peaks closer than this are the same blink
EDGE_GUARD_S = 0.15          # Ignore peaks this close to the newest edge (wait for full shape)

GO_BLINKS = 2                # Blinks needed to start driving (STOP -> FORWARD)
STOP_BLINKS = 2              # Blinks needed to brake (FORWARD -> STOP)
COMBO_WINDOW_S = 1.2         # Max time between the first and last blink of a double blink
LOCKOUT_S = 1.0              # Ignore blinks for this long after any state change


# ====================================================================
# [Student Algorithm Zone] Blink detector + state machine
# ====================================================================

class BlinkDetector:
    """Finds eye blinks in a sliding window and reports each blink once."""

    def __init__(self, sample_rate: int, threshold_uv: float, polarity: int = 1, blink_rows: int = 1):
        self.fs = sample_rate
        self.threshold_uv = threshold_uv
        self.polarity = polarity
        self.blink_rows = blink_rows       # first rows = blink channels, remaining rows = reference
        self.b, self.a = butter(4, LOWPASS_HZ / (0.5 * sample_rate), btype="low")
        self.seen = deque(maxlen=64)       # global sample index of blinks already reported
        self.last_peak_uv = 0.0            # largest candidate peak in the latest window (for tuning)
        self.signal_ok = True
        self.signal_msg = "OK"
        self.mode = "Fp1"                  # "Fp1" or "Fp1-ref" (common-mode rejection fallback)
        self.ref_uv = 0.0                  # filtered amplitude on the reference channels

    def update(self, eeg_data: np.ndarray, end_index: int) -> List[Tuple[int, float]]:
        """
        :param eeg_data: shape (channels, samples); the first `blink_rows` rows are the
                         blink channel(s) (Fp1), any further rows are reference channels
        :param end_index: global sample index of the newest sample in the window
        :return: list of (global_sample_index, peak_uV) for blinks not reported before
        """
        data = eeg_data.astype(np.float64)
        blink = np.mean(data[:self.blink_rows], axis=0)
        n = blink.size

        # --- Dead / railed channel check (on the raw blink channel) ---
        if float(np.std(blink)) < FLAT_STD_UV:
            self.signal_ok, self.signal_msg = False, "FLAT signal (no data / railed)"
            return []

        # --- Fp1 alone (cleanest when contact is good) ... ---
        y = self._smooth(blink)
        self.mode = "Fp1"
        # --- ... unless the reference channels swing too: that swing is common-mode noise
        #     (loose ear clip) shared by every channel, so subtract it: Fp1 - mean(refs) ---
        if data.shape[0] > self.blink_rows:
            ref = np.mean(data[self.blink_rows:], axis=0)
            y_ref = self._smooth(ref)
            self.ref_uv = float(np.max(np.abs(y_ref)))
            corr = float(np.corrcoef(y, y_ref)[0, 1]) if np.std(y) > 0 and np.std(y_ref) > 0 else 0.0
            if self.ref_uv > COMMON_MODE_UV and abs(corr) > COMMON_MODE_CORR:
                y = self._smooth(blink - ref)
                self.mode = "Fp1-ref"
        self.last_peak_uv = float(np.max(y)) if n else 0.0
        if float(np.max(np.abs(y))) > ARTIFACT_UV:
            self.signal_ok, self.signal_msg = False, "ARTIFACT (check ear clip / Fp1 contact)"
            return []
        self.signal_ok, self.signal_msg = True, "OK"

        # --- Find blink-shaped peaks ---
        peaks, props = find_peaks(
            y,
            height=self.threshold_uv,
            prominence=0.5 * self.threshold_uv,
            width=(BLINK_WIDTH_S[0] * self.fs, BLINK_WIDTH_S[1] * self.fs),
            distance=max(1, int(MIN_BLINK_GAP_S * self.fs)),
        )

        guard = int(EDGE_GUARD_S * self.fs)
        tol = int(MIN_BLINK_GAP_S * self.fs) // 2
        new_blinks = []
        for p, h in zip(peaks, props["peak_heights"]):
            if p < guard // 3 or p > n - guard:
                continue  # too close to the window edges: shape not reliable yet
            g = end_index - (n - 1 - p)  # convert to a global sample index
            if any(abs(g - s) <= tol for s in self.seen):
                continue  # same blink as in a previous (overlapping) window
            self.seen.append(g)
            new_blinks.append((g, float(h)))
        return new_blinks

    def _smooth(self, sig: np.ndarray) -> np.ndarray:
        """Remove DC offset / drift, fix polarity, low-pass."""
        x = self.polarity * detrend(sig)  # removes the DC offset (e.g. -61000 uV) and slow drift
        return filtfilt(self.b, self.a, x - np.median(x))


class BlinkCarController:
    """STOP --(GO_BLINKS)--> FORWARD --(STOP_BLINKS)--> STOP"""

    def __init__(self, sample_rate: int, threshold_uv: float, polarity: int = 1,
                 go_blinks: int = GO_BLINKS, stop_blinks: int = STOP_BLINKS,
                 combo_window_s: float = COMBO_WINDOW_S, verbose: bool = True,
                 blink_rows: int = 1):
        self.fs = sample_rate
        self.detector = BlinkDetector(sample_rate, threshold_uv, polarity, blink_rows)
        self.bad_since: Optional[int] = None   # global index where the signal went bad
        self.go_blinks = go_blinks
        self.stop_blinks = stop_blinks
        self.combo_window_s = combo_window_s
        self.verbose = verbose
        self.events: List[Tuple[int, str]] = []   # (global index, description) log for replay
        self.command = '0'
        self.pending: List[int] = []     # blink times waiting to form a combo
        self.last_change = -10**12       # global index of the last state change
        self.total_blinks = 0

    def step(self, eeg_data: np.ndarray, end_index: int) -> str:
        new_blinks = self.detector.update(eeg_data, end_index)

        # Safety: a brief bad window is just skipped; a sustained one brakes the car
        if not self.detector.signal_ok:
            if self.bad_since is None:
                self.bad_since = end_index
            if end_index - self.bad_since >= int(BAD_SIGNAL_STOP_S * self.fs):
                self.pending.clear()
                self._set('0', end_index, reason=self.detector.signal_msg)
            return self.command
        self.bad_since = None

        lockout = int(LOCKOUT_S * self.fs)
        combo = int(self.combo_window_s * self.fs)
        for g, h in new_blinks:
            self.total_blinks += 1
            if g - self.last_change < lockout:
                self._log(g, f"[BLINK] {h:6.1f}uV (ignored: lockout after state change)")
                continue
            self.pending = [p for p in self.pending if g - p <= combo]  # too old to pair with this one
            self.pending.append(g)
            self._log(g, f"[BLINK] {h:6.1f}uV  ({len(self.pending)} in current combo)")

        # Expire blinks that can no longer be part of a combo
        expiry = combo + int((EDGE_GUARD_S + 0.3) * self.fs)
        self.pending = [g for g in self.pending if end_index - g <= expiry]

        needed = self.go_blinks if self.command == '0' else self.stop_blinks
        if len(self.pending) >= needed:
            recent = self.pending[-needed:]
            if recent[-1] - recent[0] <= combo:
                if self.command == '0':
                    self._set('1', recent[-1], reason=f"{needed}x blink -> GO")
                else:
                    self._set('0', recent[-1], reason=f"{needed}x blink -> BRAKE")
                self.pending.clear()
        return self.command

    def _set(self, cmd: str, at_index: int, reason: str):
        if cmd != self.command:
            self._log(at_index, f"[STATE] {reason}  =>  {'FORWARD' if cmd == '1' else 'STOP'}")
            self.command = cmd
            self.last_change = at_index

    def _log(self, at_index: int, msg: str):
        self.events.append((at_index, msg))
        if self.verbose:
            print("\n" + msg)

    def status(self) -> str:
        d = self.detector
        sig = d.mode if d.signal_ok else d.signal_msg
        return (f"Peak: {d.last_peak_uv:7.1f}uV (thr {d.threshold_uv:.0f}) | "
                f"Combo: {len(self.pending)} | Blinks: {self.total_blinks} | Signal: {sig}")


_controller: Optional[BlinkCarController] = None


def custom_bci_controller(eeg_data: np.ndarray, sample_rate: int,
                          end_index: Optional[int] = None) -> str:
    """
    Process the latest EEG data window and return the robot car control command.

    :param eeg_data: NumPy array of shape (channels, samples) holding the frontal
                     channel(s) (Fp1), e.g. 1.0 s at 1000 Hz -> (1, 1000)
    :param sample_rate: Sampling rate in Hz
    :param end_index: Global sample index of the newest sample (used to count
                      each blink once). Estimated from the wall clock if omitted.
    :return: '1' (FORWARD) or '0' (STOP)
    """
    global _controller
    if _controller is None:
        _controller = BlinkCarController(sample_rate, BLINK_THRESHOLD_UV)
    if end_index is None:
        end_index = int(time.time() * sample_rate)
    return _controller.step(eeg_data, end_index)


# ====================================================================
# Offline helper: synthetic blinks for --mock-eeg
# ====================================================================

class MockBlinkInjector:
    """
    Adds scripted blink waveforms on top of the mock EEG so the controller can be
    tested without a headset. 20 s cycle:
      2.0 s + 2.4 s    : double blink -> GO
      6.0 s + 6.35 s   : double blink -> STOP
      9.0 s            : single blink -> ignored (car stays parked)
      12.0 s + 12.45 s : double blink -> GO
      15.0 s           : single blink -> ignored (car keeps driving)
      17.0 s + 17.4 s  : double blink -> STOP
    """
    CYCLE_S = 20.0
    EVENTS_S = (2.0, 2.4, 6.0, 6.35, 9.0, 12.0, 12.45, 15.0, 17.0, 17.4)
    AMPLITUDE_UV = 160.0
    SIGMA_S = 0.06

    def __init__(self, sample_rate: int):
        self.fs = sample_rate

    def apply(self, buf: np.ndarray, end_index: int, blink_rows: int = 1) -> np.ndarray:
        n = buf.shape[1]
        idx = end_index - (n - 1) + np.arange(n)          # global sample indices
        t = idx / self.fs
        out = buf.astype(np.float64)
        cycle_start = np.floor(t / self.CYCLE_S) * self.CYCLE_S
        for base in np.unique(cycle_start):
            for off in (-self.CYCLE_S, 0.0):                # include events from the previous cycle
                for ev in self.EVENTS_S:
                    t0 = base + off + ev
                    wave = self.AMPLITUDE_UV * np.exp(-0.5 * ((t - t0) / self.SIGMA_S) ** 2)
                    out[:blink_rows] += wave[None, :]   # blinks appear on Fp1 only, not the refs
        return out.astype(np.float32)


def read_window(receiver: LSLReceiver) -> Tuple[np.ndarray, int]:
    """Copy the buffer and its sample counter together (read-only use of the receiver)."""
    lock = getattr(receiver, "lock", None)
    if lock is not None and hasattr(receiver, "samples_collected"):
        with lock:
            return receiver.buffer.copy(), int(receiver.samples_collected) - 1
    buf = receiver.get_buffer()
    return buf, int(time.time() * receiver.sample_rate)


# ====================================================================
# Main Execution Pipeline (Hardware communication & I/O loop)
# ====================================================================

def main():
    global _controller

    parser = argparse.ArgumentParser(description="BCI Mind-Controlled Car (Eye-Blink Controller)")
    parser.add_argument("--port", type=str, default=None, help="Car serial port (e.g., COM13)")
    parser.add_argument("--stream", type=str, default=None, help="LSL stream name keyword (e.g., Cygnus)")
    parser.add_argument("--window", type=float, default=1.0, help="Analysis window length in seconds (default: 1.0)")
    parser.add_argument("--mock-car", action="store_true", help="Enable simulated car mode (no car hardware)")
    parser.add_argument("--mock-eeg", action="store_true", help="Enable synthetic EEG with scripted blinks (no headset)")
    parser.add_argument("--blink-channels", type=str, default=",".join(map(str, BLINK_CHANNELS)),
                        help="Stream channel indices to use (default: 0 = Fp1 in Fp1,Fp2,T7,T8,O1,O2,Fz,Pz)")
    parser.add_argument("--ref-channels", type=str, default=",".join(map(str, REF_CHANNELS)),
                        help="Reference channel indices subtracted from Fp1 (default: 4,5,7 = O1,O2,Pz; 'none' to disable)")
    parser.add_argument("--blink-threshold", type=float, default=BLINK_THRESHOLD_UV,
                        help=f"Blink peak threshold in uV (default: {BLINK_THRESHOLD_UV:.0f})")
    parser.add_argument("--invert-blink", action="store_true", help="Use if blinks appear as negative peaks")
    parser.add_argument("--go-blinks", type=int, default=GO_BLINKS, help="Blinks to start driving (default: 2)")
    parser.add_argument("--stop-blinks", type=int, default=STOP_BLINKS, help="Blinks to brake (default: 2)")
    parser.add_argument("--combo-window", type=float, default=COMBO_WINDOW_S,
                        help=f"Max seconds between the blinks of a double blink (default: {COMBO_WINDOW_S})")
    parser.add_argument("--loop", type=float, default=0.1, help="Control loop interval in seconds (default: 0.1)")
    args = parser.parse_args()

    blink_ch = tuple(int(c) for c in args.blink_channels.split(","))
    ref_ch = () if args.ref_channels.strip().lower() in ("", "none") else \
        tuple(int(c) for c in args.ref_channels.split(","))
    channels = blink_ch + ref_ch

    print("=" * 68)
    print(">> BCI Mind-Controlled Car - Eye-Blink Controller Started")
    print(f">> Window={args.window}s | Blink ch={blink_ch} | Ref ch={ref_ch or 'none'} | Threshold={args.blink_threshold:.0f}uV | "
          f"GO={args.go_blinks} blinks, STOP={args.stop_blinks} blink(s)")
    print("=" * 68)

    # 1. Initialize robot car controller
    car = CarController(port=args.port, mock=args.mock_car)
    car.stop()

    # 2. Initialize LSL EEG receiver (frontal channels Fp1 / Fp2)
    receiver = LSLReceiver(
        stream_name=args.stream,
        channel_count=len(channels),
        channel_indices=channels,
        sample_rate=1000,
        buffer_seconds=args.window,
        mock=args.mock_eeg,
    )
    sample_rate = receiver.sample_rate  # synchronized with the real stream
    injector = MockBlinkInjector(sample_rate) if receiver.mock else None
    if injector:
        print("[INFO] Mock EEG: injecting scripted blinks (see MockBlinkInjector for the timeline).")

    # 3. Blink controller
    _controller = BlinkCarController(
        sample_rate,
        threshold_uv=args.blink_threshold,
        polarity=-1 if args.invert_blink else 1,
        go_blinks=args.go_blinks,
        stop_blinks=args.stop_blinks,
        combo_window_s=args.combo_window,
        blink_rows=len(blink_ch),
    )

    print(f"\n[INFO] Waiting for data buffer to fill ({args.window}s)...")
    while not receiver.is_ready():
        time.sleep(0.2)
    print("[OK] System ready! Double blink to DRIVE / STOP.\n")

    try:
        while True:
            eeg_buffer, end_index = read_window(receiver)
            if injector:
                eeg_buffer = injector.apply(eeg_buffer, end_index, blink_rows=len(blink_ch))

            rms = float(np.sqrt(np.mean(eeg_buffer.astype(np.float64) ** 2)))
            command = custom_bci_controller(eeg_buffer, sample_rate, end_index)

            cmd_desc = {'0': 'STOP', '1': 'FORWARD'}.get(command, command)
            print(f"\r[{time.strftime('%H:%M:%S')}] RMS: {rms:6.1f}uV | {_controller.status()} | "
                  f"Cmd: '{command}' ({cmd_desc})   ", end="", flush=True)

            car.send_command(command)
            time.sleep(args.loop)

    except KeyboardInterrupt:
        print("\n\n[INFO] Interrupted by user. Safely shutting down...")
    finally:
        car.stop()
        car.close()
        receiver.close()
        print("[INFO] Program terminated successfully.")


if __name__ == "__main__":
    main()
