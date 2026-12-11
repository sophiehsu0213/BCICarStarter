"""
Hybrid backup car: jaw clench and blink combos (default: clench = FORWARD one
step, blink twice = LEFT, blink three times = RIGHT; single blinks do nothing).
Mapping and thresholds live in the profile's "hybrid" section (hybrid_calibrate).

Mode B (--turns ssvep): LEFT / RIGHT by SSVEP (two flickering targets), FORWARD
by clench, so the control still contains EEG.

  python -m final.hybrid_car --profile alice
  python -m final.hybrid_car --profile alice --turns ssvep
  python -m final.hybrid_car --profile mockhybrid --mock-eeg --mock-car --windowed

Keys: SPACE arm / disarm, ESC quit, R reset the simulated car.
Pause gesture (legal in the race): hold a clench for pause_hold_s (1.5 s) = disarm / arm;
  it never steps, and an ordinary clench therefore fires on release.
Mock EEG: J = clench, H = held clench (pause), B = single blink, N = double blink, M = triple
          blink; mode B also A / D = look left / right, S = centre.
Mock car: K / L = simulate a lost car link (write error / no echo).
The car link (final/car_link.py) is watched: if it drops, the program disarms, drops queued
commands, shows a red banner, reconnects on its own and stays DISARMED until re-armed.
"""

import argparse
import sys
import time
from pathlib import Path

import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.car_driver import SimCar, StepDriver  # noqa: E402
from final.car_link import CarLink  # noqa: E402
from final.config import CAR_NAME, LOG_DIR, load_profile  # noqa: E402
from final.eeg_source import EEGSource  # noqa: E402
from final.hybrid import HybridController  # noqa: E402
from final.ssvep_car import shutdown  # noqa: E402
from final import stimulus as st  # noqa: E402

EVENT_NAMES = {"clench": "CLENCH", "blink1": "BLINK x1", "blink2": "BLINK x2", "blink3": "BLINK x3",
               "blink4": "BLINK x4"}


def bar(screen, text, x, y, w, label, value, thr, vmax, col=st.CYAN):
    text.draw(screen, label, (x, y))
    bx = x + text.font.size("EMG (clench) ")[0]
    pygame.draw.rect(screen, st.GREY, (bx, y + 3, w, 12), 1)
    screen.fill(col if value < thr else st.GREEN, (bx, y + 3, int(w * min(1.0, max(0.0, value / vmax))), 12))
    tx = bx + int(w * min(1.0, thr / vmax))
    pygame.draw.line(screen, st.RED, (tx, y), (tx, y + 18), 2)
    text.draw(screen, f"{value:6.1f} uV  (thr {thr:.1f})", (bx + w + 8, y))


def main():
    p = argparse.ArgumentParser(description="Hybrid (clench + blink) BCI car")
    p.add_argument("--profile", default="default")
    p.add_argument("--turns", choices=("blink", "ssvep"), default="blink",
                   help="blink = blink combos turn (default); ssvep = SSVEP turns, clench forward (mode B)")
    p.add_argument("--port", default=None, help="Car serial port, e.g. COM7 (default: find --car-name, then scan)")
    p.add_argument("--car-name", default=CAR_NAME, help=f"Bluetooth name of the car (default {CAR_NAME})")
    p.add_argument("--stream", default=None)
    p.add_argument("--mock-eeg", action="store_true")
    p.add_argument("--mock-car", action="store_true")
    p.add_argument("--sim", action="store_true", help="Show the simulated car even with a real car")
    p.add_argument("--windowed", action="store_true")
    p.add_argument("--duration", type=float, default=0.0, help="Quit after this many seconds (0 = until ESC)")
    args = p.parse_args()

    prof = load_profile(args.profile)
    hp = prof["hybrid"]
    print("[INFO] Mapping: " + ", ".join(f"{EVENT_NAMES.get(k, k)} = {v.upper()}" for k, v in hp["actions"].items()
                                          if v and not (args.turns == "ssvep" and k.startswith("blink")))
          + ("; LEFT / RIGHT by SSVEP" if args.turns == "ssvep" else ""))
    src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
    car = CarLink(port=args.port, mock=args.mock_car, car_name=args.car_name)
    car.stop()
    driver = StepDriver(car, prof["step_s"], prof["settle_s"])
    sim = SimCar() if (args.mock_car or args.sim) else None
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"hybrid_{prof['name']}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    ctrl = HybridController(src, prof, driver, log_path, turns=args.turns)
    ctrl.can_arm = lambda: car.usable
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    ctrl.start()
    hold_s = float(hp.get("pause_hold_s") or 0.0)

    screen = st.open_window(args.windowed, "Hybrid BCI Car")
    w, h = screen.get_size()
    big, small = st.Text(max(18, h // 30)), st.Text(max(14, h // 48))
    warn = st.Text(max(18, h // 30), mono=False, zh=True)
    rects, _ = st.car_layout(w, h)
    targets = {lb: rects[lb] for lb in ("left", "right")} if args.turns == "ssvep" else {}
    sim_area = pygame.Rect(0, 0, int(w * 0.34), int(h * 0.36))
    sim_area.midbottom = (w // 2, h - 10)
    px = int(w * 0.30)
    bar_w = int(w * 0.16)
    cx, cy = w // 2, int(h * 0.55)

    clock = pygame.time.Clock()
    t0 = time.perf_counter()
    frame_times = []
    running = True
    try:
        while running:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    k = ev.key
                    if k == pygame.K_ESCAPE:
                        running = False
                    elif k == pygame.K_SPACE:
                        ctrl.set_armed(not ctrl.armed)
                    elif sim and k == pygame.K_r:
                        sim.reset()
                    elif args.mock_car and k in (pygame.K_k, pygame.K_l):          # simulate a lost link
                        car.mock_fail("write" if k == pygame.K_k else "silent")
                    elif args.mock_eeg and k == pygame.K_j:
                        src.mock_clench()
                        ctrl.mock_event = "clench"
                    elif args.mock_eeg and k == pygame.K_h:                       # held clench = pause gesture
                        src.mock_clench(dur_s=hold_s + 0.5 if hold_s else 2.0)
                        ctrl.mock_event = "clench_hold"
                    elif args.mock_eeg and k in (pygame.K_b, pygame.K_n, pygame.K_m):
                        n = {pygame.K_b: 1, pygame.K_n: 2, pygame.K_m: 3}[k]
                        src.mock_blinks(n)
                        ctrl.mock_event = f"blink{n}"
                    elif args.mock_eeg and targets and k in (pygame.K_a, pygame.K_d, pygame.K_s):
                        src.mock_freq = {pygame.K_a: prof["freqs"]["left"], pygame.K_d: prof["freqs"]["right"],
                                         pygame.K_s: None}[k]

            now = time.perf_counter()
            t = now - t0
            if args.duration and t >= args.duration:
                running = False
            dt = clock.tick() / 1000.0
            frame_times.append(now)
            if len(frame_times) > 120:
                frame_times.pop(0)
            if sim:
                sim.update(dt, driver.current)

            screen.fill(st.BLACK)
            for lb, r in targets.items():
                st.draw_target(screen, r, prof["freqs"][lb], t)
                big.draw(screen, f"{lb.upper()}  {prof['freqs'][lb]:g}Hz", (r.centerx, r.bottom + 8),
                         st.GREEN if driver.current == lb else st.WHITE, "midtop")
            if targets:
                pygame.draw.line(screen, st.GREY, (cx - 12, cy), (cx + 12, cy), 2)
                pygame.draw.line(screen, st.GREY, (cx, cy - 12), (cx, cy + 12), 2)

            y = int(h * 0.06)
            arm_hint = f"SPACE / clench {hold_s:g} s" if hold_s else "SPACE"
            big.draw(screen, "ARMED" if ctrl.armed else f"DISARMED ({arm_hint} to arm)", (w // 2, y),
                     st.GREEN if ctrl.armed else st.YELLOW, "midtop")
            y += big.font.get_linesize() + 10
            held = ctrl.det.clench.hold_s(src.fs)
            if hold_s and held >= 0.5:                                  # pause gesture in progress
                small.draw(screen, f"clench held {held:3.1f} / {hold_s:g} s -> "
                                   + ("PAUSE" if ctrl.armed else "RESUME"), (w // 2, y), st.CYAN, "midtop")
            y += small.font.get_linesize() + 4
            for key, label in hp["actions"].items():
                if not label or (targets and key.startswith("blink")):
                    continue
                active = driver.current == label
                small.draw(screen, f"{EVENT_NAMES.get(key, key):>9} = {label.upper()}", (px, y),
                           st.GREEN if active else st.WHITE)
                y += small.font.get_linesize() + 2
            if targets:
                small.draw(screen, "   SSVEP = LEFT / RIGHT (look at the target)", (px, y), st.WHITE)
                y += small.font.get_linesize() + 2
            y += 10
            vmax = max(3.0 * hp["clench_uv"], 1.0)
            bar(screen, small, px, y, bar_w, "EMG (clench)", ctrl.det.env, hp["clench_uv"], vmax)
            y += small.font.get_linesize() + 4
            if not targets:
                bar(screen, small, px, y, bar_w, "Fp1 (blink)", max(0.0, ctrl.det.combo.det.last_peak_uv),  # window max
                    hp["blink_uv"], 2.5 * hp["blink_uv"])
                y += small.font.get_linesize() + 4
                n_blinks = len(ctrl.det.combo.blinks)
                small.draw(screen, "blinks in combo: " + ("o " * n_blinks if n_blinks else "-"), (px, y),
                           st.CYAN if n_blinks else st.GREY)
                y += small.font.get_linesize() + 4
            if targets:
                small.draw(screen, "SSVEP (score - baseline): " + "  ".join(
                    f"{lb} {v:+.3f}" for lb, v in zip(ctrl.ssvep_labels, ctrl.ssvep_scores))
                    + f"  thr {prof['score_threshold']:.3f}  votes {ctrl.decider.count}/{prof['votes']}",
                    (px, y), st.CYAN)
                y += small.font.get_linesize() + 4
            n_ok, n_all = int(ctrl.det.valid.sum()), len(ctrl.det.valid)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 10 else 0
            blink_ok = ctrl.det.combo.det.signal_ok
            small.draw(screen, f"channels {n_ok}/{n_all}  Fp1 {ctrl.det.combo.det.signal_msg}  "
                               f"steps {driver.n_steps}  {fps:4.0f} fps", (px, y),
                       st.WHITE if blink_ok and n_ok >= 2 else st.YELLOW)
            y += small.font.get_linesize() + 8
            if time.time() - ctrl.last_event_t < 1.5:
                big.draw(screen, ctrl.last_event.upper(), (px, y), st.GREEN)
                y += big.font.get_linesize() + 4
            if time.time() - ctrl.extra_t < 2.5:
                warn.draw(screen, "眨太多下，請停 1 秒再重來  (TOO MANY BLINKS)", (px, y), st.RED)
            if args.mock_eeg:
                keys = "J clench, H hold clench, B/N/M blink x1/x2/x3" + (", A/D/S gaze" if targets else "")
                small.draw(screen, f"[MOCK EEG] {keys}", (10, 10), st.YELLOW)
            if args.mock_car:
                small.draw(screen, "[MOCK CAR] K / L = lose the link (write error / no echo)", (10, h - 26),
                           st.YELLOW)
            if sim:
                st.draw_sim(screen, sim_area, sim, driver.current, small)
            st.link_banner(screen, car)
            st.focus_hint(screen)
            pygame.display.flip()
    finally:
        shutdown(screen, driver, ctrl, src, car)
        print(f"[INFO] Log saved: {log_path}")


if __name__ == "__main__":
    main()
