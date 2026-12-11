"""
Lab tool (NOT for the competition run): measure how far one step moves the car
and tune the step durations, then save them into a profile.

  python -m final.step_test --profile alice            # real car
  python -m final.step_test --mock-car

Keys (type in the console, then Enter):
  w / a / d        one FORWARD / LEFT / RIGHT step with the current duration
  w+ w- a+ a- d+ d-  change that step duration by 0.05 s
  s                save the durations into the profile
  q                quit
Tip: aim for LEFT/RIGHT = about 30-45 degrees per step and FORWARD = about
half a car length, so a wrong command is easy to undo.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.car_driver import StepDriver  # noqa: E402
from final.car_link import CarLink  # noqa: E402
from final.config import CAR_NAME, load_profile, save_profile  # noqa: E402

KEY = {"w": "forward", "a": "left", "d": "right"}


def main():
    p = argparse.ArgumentParser(description="Tune step durations")
    p.add_argument("--profile", default="default")
    p.add_argument("--port", default=None)
    p.add_argument("--car-name", default=CAR_NAME)
    p.add_argument("--mock-car", action="store_true")
    args = p.parse_args()

    prof = load_profile(args.profile)
    car = CarLink(port=args.port, mock=args.mock_car, car_name=args.car_name)
    car.stop()
    drv = StepDriver(car, prof["step_s"], settle_s=0.0)
    try:
        while True:
            print("  durations: " + ", ".join(f"{k}={v:.2f}s" for k, v in drv.step_s.items()))
            cmd = input("[w/a/d, w+/w-/a+/a-/d+/d-, s=save, q=quit] > ").strip().lower()
            if cmd == "q":
                break
            if cmd == "s":
                prof["step_s"] = dict(drv.step_s)
                print(f"  saved -> {save_profile(prof, prof['name'] if args.profile == 'default' else args.profile)}")
            elif cmd in KEY:
                drv.execute(KEY[cmd])
                time.sleep(drv.step_s[KEY[cmd]] + 0.1)
            elif len(cmd) == 2 and cmd[0] in KEY and cmd[1] in "+-":
                lb = KEY[cmd[0]]
                drv.step_s[lb] = max(0.05, round(drv.step_s[lb] + (0.05 if cmd[1] == "+" else -0.05), 2))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        car.stop()
        car.close()


if __name__ == "__main__":
    main()
