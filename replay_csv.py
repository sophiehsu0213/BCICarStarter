"""
Replay a recorded Cygnus EEG CSV through the eye-blink controller in starter_car.py,
exactly as the live loop would see it (sliding window, fixed update interval).

Usage:
  python replay_csv.py ..\\1120EEG\\1101_110159-S.csv
  python replay_csv.py rec.csv --channel Fp1 --threshold 80 --combo-window 1.2
"""

import argparse
from typing import List, Tuple

import numpy as np

from starter_car import (BLINK_THRESHOLD_UV, COMBO_WINDOW_S, GO_BLINKS, STOP_BLINKS,
                         BlinkCarController)


def load_cygnus_csv(path: str) -> Tuple[List[str], np.ndarray, int]:
    """Return (channel names, data[channels, samples], sample_rate) from a Cygnus CSV."""
    fs = 1000
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    header_row = None
    for i, line in enumerate(lines):
        if line.lower().startswith("device sampling rate"):
            digits = "".join(ch for ch in line.split(":", 1)[1] if ch.isdigit())
            fs = int(digits) if digits else fs
        if line.startswith("Timestamp"):
            header_row = i
            break
    if header_row is None:
        raise ValueError("No 'Timestamp,...' header row found - is this a Cygnus CSV?")

    header = lines[header_row].split(",")
    skip = {"Timestamp", "Serial Number", "Event Id", "Event Date", "Event Duration",
            "Software Marker", "Software Marker Name"}
    names = [h for h in header if h and h not in skip]
    idx = [header.index(n) for n in names]
    rows = [r.split(",") for r in lines[header_row + 1:] if r.strip()]
    data = np.array([[float(r[i]) for i in idx] for r in rows]).T
    return names, data, fs


def main():
    p = argparse.ArgumentParser(description="Replay a Cygnus CSV through the blink controller")
    p.add_argument("csv")
    p.add_argument("--channel", default="Fp1", help="Channel name to use (default: Fp1)")
    p.add_argument("--ref", default="O1,O2,Pz", help="Reference channels subtracted from it ('none' to disable)")
    p.add_argument("--threshold", type=float, default=BLINK_THRESHOLD_UV)
    p.add_argument("--combo-window", type=float, default=COMBO_WINDOW_S)
    p.add_argument("--go-blinks", type=int, default=GO_BLINKS)
    p.add_argument("--stop-blinks", type=int, default=STOP_BLINKS)
    p.add_argument("--invert", action="store_true")
    p.add_argument("--window", type=float, default=1.0)
    p.add_argument("--step", type=float, default=0.1, help="Controller update interval (s)")
    args = p.parse_args()

    names, data, fs = load_cygnus_csv(args.csv)
    if args.channel not in names:
        raise SystemExit(f"Channel '{args.channel}' not in file. Available: {names}")
    refs = [] if args.ref.lower() == "none" else [r.strip() for r in args.ref.split(",")]
    missing = [r for r in refs if r not in names]
    if missing:
        raise SystemExit(f"Reference channel(s) {missing} not in file. Available: {names}")
    x = data[[names.index(c) for c in [args.channel] + refs]]
    print(f"Loaded {args.csv}: {x.shape[1] / fs:.1f}s @ {fs} Hz, channel {args.channel} "
          f"(std {x[0].std():.1f} uV), reference: {refs or 'none'}")

    ctrl = BlinkCarController(fs, args.threshold, polarity=-1 if args.invert else 1,
                              go_blinks=args.go_blinks, stop_blinks=args.stop_blinks,
                              combo_window_s=args.combo_window, verbose=False)
    win, step = int(args.window * fs), int(args.step * fs)
    driving_s = 0.0
    for end in range(win - 1, x.shape[1], step):
        cmd = ctrl.step(x[:, end - win + 1:end + 1], end)
        driving_s += args.step if cmd == '1' else 0.0

    for g, msg in ctrl.events:
        print(f"  t={g / fs:6.2f}s  {msg}")
    print(f"Blinks detected: {ctrl.total_blinks} | Final state: "
          f"{'FORWARD' if ctrl.command == '1' else 'STOP'} | Time driving: {driving_s:.1f}s")


if __name__ == "__main__":
    main()
