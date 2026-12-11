"""
Step control on top of core.CarController.

The Arduino car keeps doing the last command until it gets another one, so a
"step" = send the move command, wait step_s, send STOP. Missed or late EEG
decisions therefore never leave the car running off the track.

SimCar is a top-down simulation shown on screen in --mock-car mode, to practise
and to tune step sizes before lab time.
"""

import math
import threading
import time
from typing import Dict, Optional

from .config import CAR_CMD

# Result of one car-program session (see run_with_restart)
CAR_OK = "ok"                    # ESC / window closed / --duration reached
CAR_LOST = "lost"                # the car disconnected while driving
CAR_UNREACHABLE = "unreachable"  # a real car was requested but its port could not be opened


def connect_car(port: Optional[str], mock: bool):
    """CarController, or None if a real car was requested but could not be opened
    (CarController itself would silently fall back to mock mode)."""
    from core import CarController
    car = CarController(port=port, mock=mock)
    if not mock and car.mock:
        return None
    return car


def run_with_restart(run_once, enabled: bool = True, wait_s: float = 3.0, max_unreachable: int = 10) -> str:
    """Run one session after another until it ends normally (CAR_OK).
    CAR_LOST -> restart (the new session starts DISARMED: press SPACE again).
    CAR_UNREACHABLE -> retry; give up after max_unreachable tries in a row."""
    unreachable = 0
    while True:
        result = run_once()
        if result == CAR_OK or not enabled:
            return result
        if result == CAR_UNREACHABLE:
            unreachable += 1
            if unreachable >= max_unreachable:
                print(f"[FAIL] Car still unreachable after {unreachable} tries: giving up. "
                      "Check car power / Bluetooth pairing / --port, then start again.")
                return result
            print(f"[WARN] Car not reachable (try {unreachable}/{max_unreachable}); retrying in {wait_s:g} s ...")
        else:
            unreachable = 0
            print(f"[WARN] Car disconnected: program stopped. Restarting in {wait_s:g} s "
                  "(the car starts DISARMED: press SPACE to drive again) ...")
        time.sleep(wait_s)


class StepDriver:
    def __init__(self, car, step_s: Dict[str, float], settle_s: float = 0.3):
        self.car = car
        self.step_s = dict(step_s)
        self.settle_s = settle_s
        self.current: Optional[str] = None     # label being executed (None = stopped)
        self.last_done = 0.0                   # time.time() when the last step ended
        self.n_steps = 0
        self._busy = threading.Event()
        self._abort = threading.Event()

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def execute(self, label: str) -> bool:
        if self.busy or label not in CAR_CMD:
            return False
        self._busy.set()
        self._abort.clear()
        threading.Thread(target=self._run, args=(label,), daemon=True).start()
        return True

    def _run(self, label: str):
        try:
            self.current = label
            self.n_steps += 1
            self.car.send_command(CAR_CMD[label], force=True)
            self._abort.wait(self.step_s.get(label, 0.4))
            self.car.send_command("0", force=True)
            self.current = None
            self.last_done = time.time()
            self._abort.wait(self.settle_s)
        finally:
            self.current = None
            self._busy.clear()

    def stop(self):
        self._abort.set()
        self.car.send_command("0", force=True)
        self.current = None


class SimCar:
    """Very rough kinematics: forward = straight line, left/right = turn in place."""

    def __init__(self, speed_px_s: float = 140.0, turn_deg_s: float = 180.0):
        self.speed = speed_px_s
        self.turn = turn_deg_s
        self.reset()

    def reset(self, x: float = 0.0, y: float = 0.0, heading_deg: float = -90.0):
        self.x, self.y, self.heading = x, y, heading_deg    # -90 = up the screen
        self.trail = [(x, y)]

    def update(self, dt: float, action: Optional[str]):
        if action == "forward":
            r = math.radians(self.heading)
            self.x += self.speed * dt * math.cos(r)
            self.y += self.speed * dt * math.sin(r)
            if math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) > 4:
                self.trail.append((self.x, self.y))
        elif action == "left":
            self.heading -= self.turn * dt
        elif action == "right":
            self.heading += self.turn * dt
