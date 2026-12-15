"""
Headless test of the car-link watchdog (final/car_link.py) with the mock car: no EEG,
no window, a few seconds of CPU.

  python -m final.link_autotest
  python -m final.link_autotest --screenshot      # also save the banners as PNG in final/logs/

Checks (exit code 0 only if all pass):
  1 idle heartbeat     : STOP '0' is resent while idle
  2 no heartbeat in step: between a step's command and its STOP nothing else is sent
  3 silent link        : no echo -> LOST within timeout + 1 s; controller DISARMED, queue cleared,
                          status 'lost' (red banner); arming is refused while lost
  4 reconnect          : link back by itself, three STOPs sent, status 'info', still DISARMED
  5 write error in step: the step's STOP fails -> LOST at once, DISARMED
  6 close()            : True on a healthy link, False on a silent one (STOP not confirmed)
  7 turning speed (turn_speed_down 3, reset_up 5): after the connect and after every reconnect
                         exactly '7' x 5 then '8' x 3, all before the program can arm; none while
                         driving; 0.05 s steps ('3' then '0' 0.05 s later, no heartbeat between)
  8 reopen keeps failing: after bt_reset_after (3) failed rounds the Bluetooth reset runs once
                         (mock), then the link comes back by itself
  9 reset fails         : status 'manual' (big prompt), not usable; a manual reconnect (mock: link
                         back) is picked up automatically, prompt gone; --bt-reset off: prompt
                         after 3 rounds, no reset
 10 no echo             : the car never answers -> not usable, status 'noecho', arming refused;
                         with allow_no_echo usable, status 'warn'
 11 link log            : carlink CSV has connect / lost / reopen_try / reopen_fail / bt_reset /
                         manual_needed / reconnected / status rows
 12 auto re-arm         : ARMED when lost -> after the reconnect ARMED again only after the STOP echo
                         + rearm_hold_s; no move command within rearm_hold_s; clenches during the
                         outage / the hold and a queued command are never executed
 13 stays as it was     : DISARMED (SPACE) or PAUSED (clench hold) when lost -> still so after
 14 --no-auto-rearm     : ARMED when lost -> stays DISARMED
 15 no STOP echo        : the link opens but the STOP is not echoed -> not "reconnected", no
                         re-arm; once the echo comes back -> re-armed
 16 late open (12/15)   : an open that times out but succeeds later is taken over by the next try
                         (not left holding the port); while it runs the port is not opened again
                         (open_pending); a late port nobody takes over is closed
 17 open never returns  : one helper thread only, every retry is open_pending, close() reports it
                         (real car: resets Bluetooth so the process can end)
 18 PermissionError x2  : the port is held -> Bluetooth reset at once (not after 3 rounds) -> back
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.car_driver import StepDriver  # noqa: E402
from final.car_link import CarLink  # noqa: E402
from final.config import CYGNUS_CHANNELS, LOG_DIR, load_profile  # noqa: E402
from final.hybrid import HybridController  # noqa: E402


class FakeSource:
    """Just enough of EEGSource for HybridController.__init__ (the controller thread is not started)."""
    fs = 1000
    ch_names = list(CYGNUS_CHANNELS)
    n_total = 0

    def channel_index(self, names):
        return [self.ch_names.index(n) for n in names if n in self.ch_names]


def wait_for(cond, timeout_s: float) -> float:
    """Seconds until cond() is true, or -1 after timeout_s."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if cond():
            return time.time() - t0
        time.sleep(0.02)
    return -1.0


def speed_checks(prof, check):
    """Scenario 7: turning-speed setup on connect / reconnect, short steps."""
    up, down = 5, 3
    want = ["7"] * up + ["8"] * down
    car = CarLink(mock=True, heartbeat_s=0.3, timeout_s=1.0, reconnect_s=0.5, verbose=False,
                  speed_down=down, reset_up=up)
    first = [c for _, c in car.tx_log[:len(want) + 1]]
    check("7 connect: 7x5 8x3", first == want + ["0"] and car.usable, f"first sent {''.join(first)}")
    step_s = {"forward": 0.05, "left": 0.05, "right": 0.05}
    drv = StepDriver(car, step_s, settle_s=0.05)
    ctrl = HybridController(FakeSource(), {**prof, "step_s": step_s}, drv,
                            LOG_DIR / f"link_autotest_speed_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    ctrl.can_arm = lambda: car.usable
    car.on_lost.append(ctrl.link_lost)
    sent0 = dict(car.speed_sent)
    try:
        # short steps while armed: no speed commands, no heartbeat inside the step
        check("7 arm after setup", ctrl.set_armed(True))
        gaps, extra = [], []
        for lb in ("left", "right", "left", "forward"):
            n0 = len(car.tx_log)
            drv.execute(lb)
            time.sleep(0.2)
            seq = car.tx_log[n0:]
            cmds = [c for _, c in seq]
            if len(cmds) >= 2 and cmds[1] == "0":
                gaps.append(seq[1][0] - seq[0][0])
            else:
                extra.append("".join(cmds))
        check("7 steps 0.05 s", not extra and all(0.04 <= g <= 0.12 for g in gaps) and car.connected,
              "gaps " + ", ".join(f"{g:.3f}" for g in gaps) + (f"  odd: {extra}" if extra else ""))
        check("7 none while driving", car.speed_sent == sent0, f"sent {car.speed_sent} (before {sent0})")
        # reconnect twice: each time the full setup, before arming is possible
        for k in (1, 2):
            t_fail = time.time()
            car.mock_fail("write", down_s=1.0)
            car.send_command("0", force=True)                        # write error -> lost
            n0 = len(car.tx_log)
            t_arm = None
            t_end = time.time() + 6.0
            while time.time() < t_end and t_arm is None:
                if ctrl.set_armed(True):                              # try to arm as fast as possible
                    t_arm = time.time()
                time.sleep(0.005)
            seq = car.tx_log[n0:]
            cmds = [c for _, c in seq]
            setup = [c for c in cmds if c in ("7", "8")]
            last_speed_t = max((t for t, c in seq if c in ("7", "8")), default=None)
            ok = cmds[:3] == ["0", "0", "0"] and setup == want and t_arm is not None and \
                last_speed_t is not None and last_speed_t < t_arm
            check(f"7 reconnect {k}: 7x5 8x3", ok,
                  f"sent {''.join(cmds[:12])}; armed {t_arm - last_speed_t if ok else float('nan'):+.2f} s after the "
                  f"last speed command, {t_arm - t_fail if t_arm else float('nan'):.1f} s after the fault")
            ctrl.set_armed(False)
        check("7 totals", car.speed_sent == {"7": 3 * up, "8": 3 * down}, f"{car.speed_sent}")
    finally:
        ctrl.close()
        car.close()


def reconnect_checks(prof, check):
    """Scenarios 8-11 (task 16): Bluetooth reset, manual reconnect, no echo, link log."""
    stamp = time.strftime('%Y%m%d_%H%M%S')
    kw = dict(mock=True, heartbeat_s=0.2, timeout_s=0.6, reconnect_s=0.2, reopen_delay_s=0.2,
              bt_reset_after=3, verbose=False)
    logs = []

    # 8 reopen fails 3 rounds -> bt_reset (mock ok) -> back
    log8 = LOG_DIR / f"carlink_autotest8_{stamp}.csv"
    logs.append(log8)
    car = CarLink(log_path=log8, **kw)
    try:
        time.sleep(0.5)
        t_fail = time.time()
        car.mock_fail("silent", down_s=60.0)              # would stay down for a minute without the reset
        dt = wait_for(lambda: (car.reconnected_t or 0) > t_fail, 6.0)
        resets = car.bt_resets
        check("8 bt_reset -> back", dt >= 0 and len(resets) == 1 and resets[0][1] and car.usable,
              f"back after {dt:.1f} s, {car.attempts} rounds, bt_resets={[(ok, d) for _, ok, d in resets]}")
        check("8 reset once/outage", car.attempts == 3, f"attempts={car.attempts} (reset after round 3)")
    finally:
        car.close()

    # 9 bt_reset fails -> manual prompt -> manual reconnect picked up
    log9 = LOG_DIR / f"carlink_autotest9_{stamp}.csv"
    logs.append(log9)
    car = CarLink(log_path=log9, **kw)
    car.mock_bt_reset_ok = False
    ctrl = HybridController(FakeSource(), prof, StepDriver(car, prof["step_s"], prof["settle_s"]),
                            LOG_DIR / f"link_autotest_manual_{stamp}.csv")
    ctrl.can_arm = lambda: car.usable
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    try:
        time.sleep(0.5)
        t_fail = time.time()
        car.mock_fail("silent", down_s=60.0)
        dt = wait_for(lambda: car.manual_needed, 6.0)
        lvl, txt = car.status()
        dl, dtxt = car.detail_line()
        check("9 manual prompt", dt >= 0 and lvl == "manual" and not car.usable,
              f"after {time.time() - t_fail:.1f} s: {lvl} / {dtxt}")
        check("9 arm refused", ctrl.set_armed(True) is False)
        time.sleep(0.6)                                    # keeps trying while waiting for the person
        n = car.attempts
        car.mock_down_until = 0.0                          # "reconnected in Windows settings"
        t_man = time.time()
        dt = wait_for(lambda: (car.reconnected_t or 0) > t_man, 3.0)
        lvl, _ = car.status()
        check("9 manual -> auto pick", dt >= 0 and not car.manual_needed and lvl == "info" and car.usable,
              f"picked up {dt:.2f} s after the manual reconnect (rounds before {n}), status={lvl}")
    finally:
        ctrl.close()
        car.close()

    car = CarLink(bt_reset="off", **kw)                    # --bt-reset off: straight to the prompt
    try:
        time.sleep(0.3)
        car.mock_fail("silent", down_s=60.0)
        dt = wait_for(lambda: car.manual_needed, 5.0)
        check("9 --bt-reset off", dt >= 0 and not car.bt_resets and car.attempts == 3,
              f"manual after {car.attempts} rounds, bt_resets={len(car.bt_resets)}")
    finally:
        car.close()

    # 10 no echo
    log10 = LOG_DIR / f"carlink_autotest10_{stamp}.csv"
    logs.append(log10)
    car = CarLink(log_path=log10, mock_echo=False, **kw)
    ctrl = HybridController(FakeSource(), prof, StepDriver(car, prof["step_s"], prof["settle_s"]),
                            LOG_DIR / f"link_autotest_noecho_{stamp}.csv")
    ctrl.can_arm = lambda: car.usable
    try:
        time.sleep(0.5)
        lvl, _ = car.status()
        check("10 no echo blocks", not car.usable and lvl == "noecho" and ctrl.set_armed(True) is False,
              f"usable={car.usable} status={lvl} detail={car.detail_line()[1]!r}")
    finally:
        ctrl.close()
        car.close()
    car = CarLink(mock_echo=False, allow_no_echo=True, **kw)
    try:
        lvl, _ = car.status()
        check("10 --allow-no-echo", car.usable and lvl == "warn", f"usable={car.usable} status={lvl}")
    finally:
        car.close()

    # 11 link log contents
    import csv
    ev = {}
    for f in logs:
        with open(f, encoding="utf-8") as fh:
            ev[f.name] = {r["event"] for r in csv.DictReader(fh)}
    need8 = {"connect", "status", "lost", "reopen_try", "reopen_fail", "bt_reset", "reconnected"}
    need9 = need8 | {"manual_needed"}
    miss8, miss9 = need8 - ev[log8.name], need9 - ev[log9.name]
    check("11 link log events", not miss8 and not miss9 and "connect" in ev[log10.name],
          f"missing 8:{sorted(miss8)} 9:{sorted(miss9)}  ({log8.name})")


def rearm_checks(prof, check):
    """Scenarios 12-15 (task 17): automatic re-arm after a reconnect."""
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log12 = LOG_DIR / f"carlink_autotest12_{stamp}.csv"
    car = CarLink(mock=True, heartbeat_s=0.2, timeout_s=0.6, reconnect_s=0.2, reopen_delay_s=0.2,
                  verbose=False, log_path=log12)
    drv = StepDriver(car, prof["step_s"], prof["settle_s"])
    ctrl = HybridController(FakeSource(), prof, drv, LOG_DIR / f"link_autotest_rearm_{stamp}.csv")
    ctrl.can_arm = lambda: car.usable
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    ctrl.rearm.log = car.log_event
    car.resume_hint = ctrl.rearm.hint
    hold = ctrl.rearm.hold_s
    moves = lambda a, b: [c for t, c in car.tx_log if a <= t <= b and c not in ("0", "7", "8")]  # noqa: E731

    def outage(down_s=0.8, during=None):
        """Lose the link, optionally call during() while it is down; return when re-arm is decided."""
        t_fail = time.time()
        car.mock_fail("silent", down_s=down_s)
        wait_for(lambda: not car.connected, 2.0)
        if during:
            during()
        wait_for(lambda: (car.reconnected_t or 0) > t_fail, 5.0)
        return t_fail

    try:
        time.sleep(0.4)
        # 12 ARMED -> lost -> re-armed after STOP echo + hold, nothing driven meanwhile
        check("12 arm", ctrl.set_armed(True))
        ctrl.pending.append(("clench", "forward", 0, time.time()))         # queued before the loss
        drop0 = ctrl.dropped
        outage(during=lambda: [ctrl.act(e, 0) for e in ("clench", "clench2", "clench_hold")])
        t_back = car.reconnected_t
        lvl, txt = car.status()
        armed_early = ctrl.armed
        hint_ok = "自動繼續" in txt
        time.sleep(0.3)
        lab_hold, _ = ctrl.act("clench3", 0)                                  # inside the hold: dropped
        dt = wait_for(lambda: ctrl.armed, hold + 1.0)
        t_arm = ctrl.rearm.rearmed_t or 0
        check("12 re-armed", dt >= 0 and not armed_early and car.stop_reply_t is not None
              and car.stop_reply_t <= t_back <= t_arm and t_arm - t_back >= hold - 0.05,
              f"STOP echo -> reconnected +{(t_back - car.stop_reply_t) * 1000:.0f} ms -> ARMED "
              f"+{t_arm - t_back:.2f} s (hold {hold:g} s)")
        check("12 banner text", lvl == "info" and hint_ok, txt)
        time.sleep(0.4)
        mv = moves(t_back, time.time())
        check("12 nothing driven", not mv and lab_hold == "" and not ctrl.pending
              and ctrl.dropped - drop0 == 4,
              f"move cmds after the reconnect {mv}, dropped {ctrl.dropped - drop0} events (3 in outage + 1 in hold)")
        ok_lab, ok_ex = ctrl.act("clench", 0)
        time.sleep(0.05)
        check("12 drives after", ok_lab == "forward" and ok_ex, f"clench after re-arm -> {ok_lab} executed={ok_ex}")
        while drv.busy:
            time.sleep(0.02)

        # 13 DISARMED / PAUSED stay so
        ctrl.set_armed(False)                                                   # SPACE
        outage()
        time.sleep(hold + 0.4)
        check("13 DISARMED stays", not ctrl.armed, f"armed={ctrl.armed}")
        ctrl.set_armed(True)
        lab, _ = ctrl.act("clench_hold", 0)                                    # pause gesture
        paused = lab == "pause" and not ctrl.armed
        outage()
        time.sleep(hold + 0.4)
        check("13 PAUSED stays", paused and not ctrl.armed, f"pause gesture -> {lab}, armed after={ctrl.armed}")

        # 14 --no-auto-rearm
        ctrl.rearm.enabled = False
        ctrl.set_armed(True)
        outage()
        time.sleep(hold + 0.4)
        lvl, txt = car.status()
        check("14 --no-auto-rearm", not ctrl.armed and "SPACE" in txt, f"armed={ctrl.armed}; {txt}")
        ctrl.rearm.enabled = True

        # 15 STOP not echoed after the reopen -> not reconnected, no re-arm
        ctrl.set_armed(True)
        car.mock_stop_reply_ok = False
        t_fail = time.time()
        n_back = ctrl.rearm.count
        car.mock_fail("silent", down_s=0.5)
        time.sleep(2.5)
        no_back = (car.reconnected_t or 0) < t_fail and not ctrl.armed and ctrl.rearm.count == n_back
        car.mock_stop_reply_ok = True
        dt = wait_for(lambda: ctrl.armed, 4.0)
        check("15 no STOP echo", no_back and dt >= 0,
              f"no reconnect / re-arm while the STOP is not echoed; re-armed {dt:.1f} s after the echo returned")
    finally:
        ctrl.close()
        car.close()
    import csv
    with open(log12, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    det = [r["detail"] for r in rows if r["event"] in ("auto_rearm", "stop_reply")]
    check("12-15 link log", any(d == "ARMED" for d in det) and any(d.startswith("no:") for d in det)
          and "NO REPLY" in det, f"auto_rearm / stop_reply rows: {det}")


class FakeSerial:
    """serial.Serial stand-in for scenarios 16-17: open takes delay_s (None = never returns)."""
    calls = 0

    def __init__(self, delay_s, gate=None):
        self.delay_s, self.gate, self.closed = delay_s, gate, False

    @classmethod
    def factory(cls, delay_s, gate=None, made=None):
        def make(dev, *a, **k):
            cls.calls += 1
            if delay_s is None:
                gate.wait()
                raise OSError("released by the test")
            time.sleep(delay_s)
            s = cls(delay_s)
            if made is not None:
                made.append(s)
            return s
        return make

    def close(self):
        self.closed = True


def open_checks(check):
    """Scenarios 16-18 (task 19): a Bluetooth open that outlives its timeout."""
    import threading as _th
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log = LOG_DIR / f"carlink_autotest16_{stamp}.csv"
    car = CarLink(mock=True, verbose=False, log_path=log, open_timeout_s=0.3)
    try:
        # 16 late success -> adopted
        made = []
        car.serial_factory = FakeSerial.factory(0.6, made=made)
        s1, e1 = car._open_port("COM7")
        s2, e2 = car._open_port("COM7")
        time.sleep(0.5)
        s3, e3 = car._open_port("COM7")
        check("16 late open adopted", s1 is None and "timed out" in e1 and s2 is None and "open_pending" in e2
              and s3 is not None and s3 is made[0] and not s3.closed and len(made) == 1,
              f"1st: {e1}; 2nd: {e2.split(':')[0]}; after 0.8 s: took over the late port (closed={s3.closed})")
        # 16 late success nobody takes over -> closed
        made2 = []
        car.serial_factory = FakeSerial.factory(0.6, made=made2)
        car._open_port("COM8")
        time.sleep(0.5)
        car._release_pending()
        check("16 unused late port closed", len(made2) == 1 and made2[0].closed and car.late_closed == 1,
              f"late COM8 closed={made2[0].closed if made2 else None}")
        # 17 never returns
        gate = _th.Event()
        FakeSerial.calls = 0
        car.serial_factory = FakeSerial.factory(None, gate)
        errs = [car._open_port("COM9")[1] for _ in range(3)]
        stuck = car.pending_opens()
        check("17 one stuck open", FakeSerial.calls == 1 and "timed out" in errs[0]
              and all("open_pending" in e for e in errs[1:]) and stuck == ["COM9"],
              f"helper threads {FakeSerial.calls}, retries {[e.split(':')[0] for e in errs[1:]]}, pending {stuck}")
    finally:
        car.close()
        gate.set()
    import csv
    with open(log, encoding="utf-8") as fh:
        ev = [r["event"] for r in csv.DictReader(fh)]
    check("17 close() reports it", "stuck_open" in ev and "late_open" in ev and "late_open_adopted" in ev
          and "late_open_closed" in ev, f"events {sorted(set(ev) - {'status'})}")

    # 18 PermissionError twice -> bt_reset now
    car = CarLink(mock=True, heartbeat_s=0.2, timeout_s=0.6, reconnect_s=0.2, reopen_delay_s=0.2,
                  bt_reset_after=10, verbose=False)
    try:
        time.sleep(0.3)
        car.mock_open_error = "SerialException: PermissionError(13, 'Access denied')"
        t_fail = time.time()
        car.mock_fail("silent", down_s=60.0)
        dt = wait_for(lambda: (car.reconnected_t or 0) > t_fail, 5.0)
        check("18 PermissionError -> bt_reset", dt >= 0 and len(car.bt_resets) == 1 and car.attempts <= 3,
              f"back after {dt:.1f} s, {car.attempts} rounds (bt_reset_after 10), bt_resets {len(car.bt_resets)}")
    finally:
        car.close()


def main():
    p = argparse.ArgumentParser(description="Car-link watchdog test (mock car)")
    p.add_argument("--profile", default="mockhybrid")
    p.add_argument("--screenshot", action="store_true", help="Render the banners into final/logs/link_banner_*.png")
    args = p.parse_args()

    prof = load_profile(args.profile)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    car = CarLink(mock=True, heartbeat_s=0.3, timeout_s=1.0, reconnect_s=0.5)
    drv = StepDriver(car, prof["step_s"], prof["settle_s"])
    ctrl = HybridController(FakeSource(), prof, drv, LOG_DIR / f"link_autotest_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    ctrl.can_arm = lambda: car.usable
    car.on_lost.append(ctrl.link_lost)
    car.on_reconnect.append(ctrl.link_back)
    results = []
    shots = {}

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"  {name:<22} {'PASS' if ok else 'FAIL'}  {detail}")

    def shot(tag):
        if args.screenshot:
            shots[tag] = car.status()

    try:
        # 1 idle heartbeat
        n0 = len(car.tx_log)
        time.sleep(1.0)
        beats = [c for _, c in car.tx_log[n0:]]
        check("1 idle heartbeat", len(beats) >= 2 and set(beats) == {"0"}, f"{len(beats)} x '0' in 1 s")

        # 2 no heartbeat during a step
        ctrl.set_armed(True)
        n0 = len(car.tx_log)
        drv.execute("forward")
        time.sleep(prof["step_s"]["forward"] + 0.1)
        seq = car.tx_log[n0:]
        cmds = [c for _, c in seq]
        if cmds[:2] == ["1", "0"]:
            gap = seq[1][0] - seq[0][0]
            check("2 no beat in step", gap >= prof["step_s"]["forward"] - 0.02,
                  f"'1' then '0' after {gap:.2f} s (step {prof['step_s']['forward']:g} s)")
        else:
            check("2 no beat in step", False, f"sent {cmds}")
        while drv.busy:
            time.sleep(0.02)

        # 3 silent link
        ctrl.pending.append(("clench", "forward", 0, time.time()))      # a queued command must be dropped
        shot("ok")
        t_fail = time.time()
        car.mock_fail("silent", down_s=2.0)
        dt = wait_for(lambda: not car.connected, 3.0)
        lvl, _ = car.status()
        check("3 silent -> lost", 0 <= dt <= car.timeout_s + 1.0, f"lost after {dt:.2f} s ({car.lost_reason})")
        check("3 disarmed + queue", not ctrl.armed and not ctrl.pending and ctrl.car_event.startswith("lost"),
              f"armed={ctrl.armed} pending={len(ctrl.pending)} car_event={ctrl.car_event!r}")
        check("3 red banner", lvl == "lost", f"status={lvl}")
        shot("lost")
        check("3 arm refused", ctrl.set_armed(True) is False and not ctrl.armed)

        # 4 reconnect
        n0 = len(car.tx_log)
        dt = wait_for(lambda: (car.reconnected_t or 0) > t_fail, 5.0)    # set after the 3 STOPs + callbacks
        lvl, _ = car.status()
        first = [c for _, c in car.tx_log[n0:n0 + 3]]
        check("4 reconnect", dt >= 0, f"back {time.time() - t_fail:.1f} s after the failure (mock down 2 s)")
        check("4 three STOPs", first == ["0", "0", "0"], f"first sent {first}")
        check("4 green banner", lvl == "info", f"status={lvl}")
        shot("info")
        check("4 not armed in hold", not ctrl.armed and ctrl.car_event.startswith("reconnected"),
              f"armed={ctrl.armed} car_event={ctrl.car_event!r}")

        # 5 write error during a step
        check("5 arm again", ctrl.set_armed(True))
        drv.execute("left")
        time.sleep(0.05)
        car.mock_fail("write", down_s=1.0)
        t_fail = time.time()
        dt = wait_for(lambda: not car.connected, prof["step_s"]["left"] + 1.0)
        check("5 write err -> lost", dt >= 0 and not ctrl.armed,
              f"lost {time.time() - t_fail:.2f} s after the fault ({car.lost_reason}), armed={ctrl.armed}")
        wait_for(lambda: car.connected, 4.0)
        while drv.busy:
            time.sleep(0.02)

        # 6 close()
        check("6 close healthy", car.close() is True)
        bad = CarLink(mock=True, verbose=False)
        bad.mock_fail("silent")
        check("6 close silent", bad.close() is False)
    finally:
        ctrl.close()
        car._running = False

    speed_checks(prof, check)
    reconnect_checks(prof, check)
    rearm_checks(prof, check)
    open_checks(check)

    if args.screenshot and shots:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame
        from final import stimulus as st
        pygame.init()
        screen = pygame.display.set_mode((1280, 720))
        for tag, status in shots.items():
            screen.fill(st.BLACK)
            st.link_banner(screen, type("S", (), {"status": staticmethod(lambda s=status: s)})())
            out = LOG_DIR / f"link_banner_{tag}.png"
            pygame.image.save(screen, str(out))
            print(f"  banner '{tag}' -> {out}")
        pygame.quit()

    ok = all(results)
    print(f"\nRESULT: {'PASS' if ok else 'FAIL'}  ({sum(results)}/{len(results)} checks)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
