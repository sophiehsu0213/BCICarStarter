"""
Lab day, one command: channel check -> record -> calibrate -> test drive.

Run from the repository root:
  python -m final.lab_day --subject alice                       # real headset + car
  python -m final.lab_day --subject alice --from calibrate      # already recorded
  python -m final.lab_day --subject labtest --mock-eeg --mock-car --yes --drive-s 10   # no hardware

Between steps: Enter = run the step, s = skip it, q = quit.
Each step calls the existing tools (record_session, calibrate, ssvep_car) as
subprocesses, so what runs here is exactly what runs when they are used alone.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `python final/lab_day.py`

from final.config import RECORDING_DIR, load_profile, ordered_freqs  # noqa: E402
from final.record_session import build_plan  # noqa: E402

STEPS = ("check", "record", "calibrate", "drive")
TITLES = {"check": "連線與通道檢查", "record": "錄製校正資料", "calibrate": "校正（算門檻、存設定檔）",
          "drive": "試車"}
# record_session parameters used here (passed explicitly so the time estimate matches the run)
REC = {"reps": 5, "cue": 1.5, "stim": 5.0, "rest": 2.5, "eyes_blocks": 3, "eyes": 6.0, "idle_per_block": 2}
CHECK_S = 3.0          # seconds of EEG judged by the channel check

if hasattr(sys.stdout, "reconfigure"):   # never crash on a console that cannot print a character
    sys.stdout.reconfigure(errors="replace")


class Quit(Exception):
    pass


def ask(msg: str, args) -> str:
    """Prompt; returns '' (Enter), 's', 'q' or other text lower-cased. --yes answers Enter."""
    if args.yes:
        print(f"{msg} [--yes: Enter]")
        return ""
    try:
        ans = input(msg).strip().lower()
    except EOFError:            # input ran out (piped answers): stop rather than guess
        ans = "q"
    if ans == "q":
        raise Quit()
    return ans


def header(i: int, step: str):
    print("\n" + "=" * 64 + f"\n 步驟 {i + 1}/4：{TITLES[step]}\n" + "=" * 64)


def run_module(module: str, *argv: str) -> int:
    cmd = [sys.executable, "-m", f"final.{module}", *argv]
    print("$ " + " ".join(cmd[1:]), flush=True)
    return subprocess.call(cmd, cwd=str(Path(__file__).resolve().parent.parent))


def latest_recording(subject: str):
    recs = sorted(RECORDING_DIR.glob(f"{subject}_*.npz"), key=lambda p: p.stat().st_mtime)
    return recs[-1] if recs else None


# ---------------------------------------------------------------- step 1
def step_check(args, ctx) -> bool:
    from final.eeg_source import EEGSource
    from final.ssvep import SSVEPClassifier

    while True:
        try:
            src = EEGSource(stream_name=args.stream, mock=args.mock_eeg).start()
            break
        except RuntimeError as e:
            print(f"\n[錯誤] {e}")
            print("  -> 確認 Cygnus 已開始串流（LSL 打開）、與這台電腦在同一網路；防火牆允許 python。")
            if ask("  Enter = 重試、s = 跳過檢查、q = 離開： ", args) == "s":
                return True
    try:
        need = int(CHECK_S * src.fs)
        t0, n0 = time.time(), src.n_total
        deadline = t0 + CHECK_S + 5.0
        while src.n_total - n0 < need and time.time() < deadline:
            time.sleep(0.1)
        got = src.n_total - n0
        rate = got / max(time.time() - t0, 1e-6)
        raw, _ = src.latest(need)
    finally:
        src.close()
    print(f"\n  標稱取樣率 {src.fs} Hz，實測約 {rate:.0f} Hz（{got} 筆 / {CHECK_S:g} 秒）")
    if raw is None:
        print("  [錯誤] 收不到足夠的資料：stream 有找到但沒有在送資料。")
        return ask("  Enter = 仍繼續、q = 離開： ", args) == ""
    if rate < 0.8 * src.fs:
        print("  [警告] 實際收到的資料明顯少於取樣率：藍牙/網路不穩，靠近一點或換 USB 接收器。")

    x = raw - raw.mean(axis=1, keepdims=True)
    good = SSVEPClassifier.valid_channels(raw)      # same rule the classifier applies online
    print(f"\n  {'通道':<6}{'std (uV)':>12}{'ptp (uV)':>14}   狀態")
    for name, sd, pp, ok in zip(src.ch_names, x.std(axis=1), np.ptp(x, axis=1), good):
        print(f"  {name:<6}{sd:12.1f}{pp:14.1f}   {'好' if ok else '壞'}")
    ctx["good_channels"] = [n for n, ok in zip(src.ch_names, good) if ok]

    need_ch = load_profile(args.subject)["channels"]
    bad = [c for c in need_ch if c not in ctx["good_channels"]]
    if bad:
        print("\n" + "!" * 64)
        print(f"  [警告] SSVEP 用的通道 {', '.join(bad)} 是壞的！")
        print("  -> 補導電膠、壓緊電極、檢查參考/接地電極，再重做這一步。")
        print("!" * 64)
        if ask("  要繼續嗎？ y = 仍繼續、Enter = 停下來（修好後用 --from check 重做）： ", args) != "y" \
                and not args.yes:
            raise Quit()
    else:
        print(f"\n  [OK] SSVEP 通道 {', '.join(need_ch)} 都正常。")
    return True


# ---------------------------------------------------------------- step 2
def step_record(args, ctx) -> bool:
    prof = load_profile(args.subject)
    labels, freqs = ordered_freqs(prof)
    if args.freqs:
        freqs = [float(v) for v in args.freqs.split(",")]
    plan = build_plan(labels, REC["reps"], REC["cue"], REC["stim"], REC["rest"], REC["eyes_blocks"],
                      REC["eyes"], REC["idle_per_block"])
    total = sum(d for *_, d in plan)
    print(f"  頻率：" + "、".join(f"{lb} {f:g} Hz" for lb, f in zip(labels, freqs)))
    print(f"  約 {total / 60:.1f} 分鐘（{len(plan)} 段）。操作人：坐穩、下巴放鬆、依畫面提示注視紅框；"
          f"休息時才眨眼。")
    if not (args.mock_eeg or args.yes):
        print("  視窗出現後按 SPACE 開始；中途 ESC 可中止（已錄部分仍會存檔）。")
    argv = ["--subject", args.subject]
    for k, v in REC.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    if args.freqs:
        argv += ["--freqs", args.freqs]
    if args.stream:
        argv += ["--stream", args.stream]
    if args.mock_eeg:
        argv.append("--mock-eeg")
    if args.mock_eeg or args.yes:
        argv.append("--autostart")
    if args.windowed:
        argv.append("--windowed")
    before = latest_recording(args.subject)
    code = run_module("record_session", *argv)
    rec = latest_recording(args.subject)
    if code != 0 or rec is None or rec == before:
        print(f"  [錯誤] 錄製沒有產生新檔（exit {code}）。")
        return False
    ctx["recording"] = rec
    print(f"  [OK] 錄製檔：{rec}")
    return True


# ---------------------------------------------------------------- step 3
def step_calibrate(args, ctx) -> bool:
    rec = Path(args.recording) if args.recording else ctx.get("recording") or latest_recording(args.subject)
    if rec is None or not Path(rec).exists():
        print(f"  [錯誤] 找不到 {args.subject} 的錄製檔（final/recordings/{args.subject}_*.npz）；"
              f"先做「錄製」或用 --recording 指定。")
        return False
    print(f"  錄製檔：{rec}")
    code = run_module("calibrate", str(rec), "--subject", args.subject)
    rep_path = Path(rec).with_name(Path(rec).stem + "_calib.json")
    if code != 0 or not rep_path.exists():
        print(f"  [錯誤] 校正失敗（exit {code}），見上方訊息。")
        return False
    summarize(json.loads(rep_path.read_text(encoding="utf-8")))
    return True


def summarize(rep: dict):
    r = rep["rule"]
    ok_acc = rep.get("accuracy", 1.0) >= rep.get("target_acc", 0.0)
    ok = r.get("tier", 0) == 2 and ok_acc
    print("\n" + "-" * 64 + "\n  校正摘要")
    print(f"  視窗 {rep['window_s']:g} 秒（{'FBCCA' if rep['fbcca'] else 'CCA'}），"
          f"離線正確率 {rep.get('accuracy', float('nan')) * 100:.0f}%")
    print(f"  規則：門檻 {r['threshold']:.4f}、差距 {r['margin']:.3f}、連續 {r['votes']} 票")
    print("  各方向正確步數/分：" + "、".join(f"{lb} {v:.1f}" for lb, v in r["correct_per_min_by_class"].items())
          + f"（目標每個 ≥ {rep.get('min_steps', 0):g}）")
    print(f"  誤觸：注視中央 {r['idle_fp']} 次 / {r['idle_eval_s']:.0f} 秒（{r['idle_fp_per_min']:.2f}/分），"
          f"閉眼 {r['closed_fp']} 次；錯誤指令 {r['wrong_ratio'] * 100:.0f}%")
    if ok:
        print("  [OK] 達標，可以試車。")
    else:
        why = []
        if not ok_acc:
            why.append("離線正確率低於目標")
        if r.get("tier", 0) == 0:
            why.append("誤觸/錯誤超過上限")
        elif r.get("tier", 0) == 1:
            weakest = min(r["correct_per_min_by_class"], key=r["correct_per_min_by_class"].get)
            why.append(f"最弱方向（{weakest}）步數不足")
        print(f"  [未達標] {'；'.join(why)}。")
        print("  建議：換頻率或重錄（例如 --freqs 8,12,15 或 12,15,20；先檢查 O1/O2/Pz 接觸）。")
    print("-" * 64)


# ---------------------------------------------------------------- step 4
def step_drive(args, ctx) -> bool:
    base = ["--profile", args.subject]
    if args.mock_eeg:
        base.append("--mock-eeg")
    if args.windowed:
        base.append("--windowed")
    if args.stream:
        base += ["--stream", args.stream]
    if args.drive_s:
        base += ["--duration", str(args.drive_s)]
    print("  車子視窗：SPACE 啟動/停止（ARMED 才會動），ESC 結束。")
    car = "sim" if args.mock_car else args.car
    while True:
        if car == "ask":
            ans = ask("  Enter = 先用模擬車、r = 接真車、s = 結束試車、q = 離開： ", args)
            if ans == "s":
                return True
            mode = "real" if ans == "r" else "sim"
        else:
            mode = car
        if mode == "sim":
            code = run_module("ssvep_car", *base, "--mock-car", "--sim")
        else:
            code = run_module("ssvep_car", *base, *(["--port", args.port] if args.port else []))
        if code != 0:
            print(f"  [錯誤] ssvep_car 結束碼 {code}；若是車子連不上，確認藍牙已配對、COM port 正確（--port）。")
        if car != "ask" or args.yes:
            return code == 0
        car = "ask"


RUN = {"check": step_check, "record": step_record, "calibrate": step_calibrate, "drive": step_drive}


def main():
    p = argparse.ArgumentParser(description="Lab day: check -> record -> calibrate -> drive")
    p.add_argument("--subject", required=True, help="Operator name (profile final/profiles/<subject>.json)")
    p.add_argument("--from", dest="start", choices=STEPS, default="check", help="Start at this step")
    p.add_argument("--recording", default=None, help="Recording to calibrate (default: newest of the subject)")
    p.add_argument("--freqs", default=None, help="Record with these frequencies left,forward,right, e.g. 8,12,15")
    p.add_argument("--stream", default=None, help="LSL stream name keyword, e.g. Cygnus")
    p.add_argument("--port", default=None, help="Car serial port, e.g. COM13 (default: auto-detect)")
    p.add_argument("--car", choices=("ask", "sim", "real"), default="ask",
                   help="Test drive with the simulated car, the real car, or ask (default)")
    p.add_argument("--mock-eeg", action="store_true", help="Synthetic EEG (no headset)")
    p.add_argument("--mock-car", action="store_true", help="No car (test drive on the simulated car only)")
    p.add_argument("--windowed", action="store_true", help="Windows instead of full screen")
    p.add_argument("--yes", action="store_true", help="Answer every prompt with Enter (unattended test)")
    p.add_argument("--drive-s", type=float, default=0.0, help="End the test drive after this many s (0 = ESC)")
    args = p.parse_args()

    todo = STEPS[STEPS.index(args.start):]
    print(f"[lab_day] 操作人 {args.subject}；步驟：" + " -> ".join(TITLES[s] for s in todo))
    print("每步開始前：Enter = 執行、s = 跳過、q = 離開。")
    ctx = {}
    try:
        for step in todo:
            header(STEPS.index(step), step)
            if ask("Enter 開始 / s 跳過 / q 離開： ", args) == "s":
                print("  （跳過）")
                continue
            if not RUN[step](args, ctx):
                if args.yes:                       # unattended: never continue past a failure
                    raise Quit()
                if ask("  這一步沒有成功。Enter = 仍繼續下一步、q = 離開： ", args) != "":
                    raise Quit()
    except Quit:
        print("\n[lab_day] 離開。之後可用 --from <步驟> 接著做：" + " / ".join(STEPS))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[lab_day] 中斷。")
        sys.exit(1)
    print(f"\n[lab_day] 完成。開車：python -m final.ssvep_car --profile {args.subject}")


if __name__ == "__main__":
    main()
