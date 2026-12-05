"""
Offline calibration from a record_session.py file -> operator profile.

  python -m final.calibrate final/recordings/alice_20261208_141500.npz
  python -m final.calibrate rec.npz --subject alice --no-save   # report only

What it does
  1. Channel check (dead / railed / noisy channels).
  2. For each window length: classification accuracy (argmax of FBCCA scores)
     over sliding windows inside the STIM periods, plus the confusion matrix.
  3. Picks the shortest window reaching --target-acc, then searches
     (threshold, margin, votes) by replaying the real decision rule over each
     trial: maximise correct detections while keeping wrong commands and
     false triggers during "idle" (look at the centre) low.
  4. Eyes closed vs open alpha ratio (backup paradigm).
  5. Saves final/profiles/<subject>.json and a JSON report next to the recording.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from final.config import LABELS, load_profile, save_profile  # noqa: E402
from final.ssvep import Decider, SSVEPClassifier, alpha_ratio  # noqa: E402

ONSET_SKIP_S = 0.3   # ignore the first part of each STIM period (SSVEP build-up)


def load_recording(path: Path):
    z = np.load(path, allow_pickle=False)
    rec = {k: z[k] for k in z.files}
    rec["fs"] = int(rec["fs"])
    rec["ch_names"] = [str(c) for c in rec["ch_names"]]
    rec["marker_labels"] = [str(m) for m in rec["marker_labels"]]
    rec["meta"] = json.loads(str(rec["meta"]))
    return rec


def epochs_of(rec):
    """List of (kind, label, start_sample, end_sample) from consecutive markers."""
    idx = np.searchsorted(rec["timestamps"], rec["marker_times"])
    out = []
    for i, m in enumerate(rec["marker_labels"]):
        kind, _, lb = m.partition(":")
        end = idx[i + 1] if i + 1 < len(idx) else rec["data"].shape[1]
        out.append((kind, lb, int(idx[i]), int(min(end, rec["data"].shape[1]))))
    return out


def channel_report(rec):
    rows = []
    for name, x in zip(rec["ch_names"], rec["data"].astype(np.float64)):
        x = x - np.median(x)
        std, ptp = float(np.std(x)), float(np.ptp(x))
        status = "DEAD/RAILED" if std < 0.05 else ("NOISY" if std > 200 else "ok")
        rows.append({"channel": name, "std_uV": round(std, 1), "ptp_uV": round(ptp, 1), "status": status})
    return rows


def score_epochs(rec, eps, ch_idx, labels, freqs, prof, window_s):
    """Per STIM epoch: (true label, array of score vectors in time order)."""
    fs = rec["fs"]
    clf = SSVEPClassifier(fs, freqs, prof["harmonics"], window_s, prof["fbcca"])
    step = int(prof["update_s"] * fs)
    data = rec["data"][ch_idx].astype(np.float64)
    out = []
    for kind, lb, s, e in eps:
        if kind != "stim":
            continue
        first_end = s + int((ONSET_SKIP_S + window_s) * fs)
        seq = []
        for end in range(first_end, e + 1, step):
            if end - clf.n_need < 0:
                continue
            sc, _ = clf.scores(data[:, end - clf.n_need:end])
            if sc is not None:
                seq.append(sc)
        if seq:
            out.append((lb, np.array(seq)))
    return out


def accuracy(scored, labels):
    lab_idx = {lb: i for i, lb in enumerate(labels)}
    conf = np.zeros((len(labels), len(labels)), dtype=int)
    for lb, seq in scored:
        if lb not in lab_idx:
            continue
        for pred in seq.argmax(axis=1):
            conf[lab_idx[lb], pred] += 1
    n = conf.sum()
    return (float(np.trace(conf) / n) if n else 0.0), conf


def simulate(scored, labels, thr, margin, votes, update_s):
    """Replay the online rule over each trial (Decider restarts each trial)."""
    correct_first = n_target = wrong = total_dec = idle_fp = 0
    idle_time = target_time = 0.0
    latencies = []
    for lb, seq in scored:
        d = Decider(labels, thr, margin, votes)
        decs = [(i, d.update(sc)) for i, sc in enumerate(seq)]
        decs = [(i, x) for i, x in decs if x]
        dur = len(seq) * update_s
        if lb == "idle":
            idle_fp += len(decs)
            idle_time += dur
            continue
        n_target += 1
        target_time += dur
        total_dec += len(decs)
        wrong += sum(1 for _, x in decs if x != lb)
        if decs and decs[0][1] == lb:
            correct_first += 1
            latencies.append(decs[0][0] * update_s)
    return {
        "detect_rate": correct_first / n_target if n_target else 0.0,
        "wrong_ratio": wrong / total_dec if total_dec else 0.0,
        "decisions_per_min": 60 * total_dec / target_time if target_time else 0.0,
        "idle_fp_per_min": 60 * idle_fp / idle_time if idle_time else float("nan"),
        "first_latency_s": float(np.mean(latencies)) if latencies else float("nan"),
    }


def search_rule(scored, labels, prof, max_wrong, max_idle_fp):
    all_scores = np.concatenate([seq for _, seq in scored])
    best_vals = np.sort(all_scores, axis=1)[:, -1]
    thrs = np.unique(np.round(np.quantile(best_vals, np.linspace(0.05, 0.95, 37)), 4))
    margins = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08]
    votes_list = [2, 3, 4, 5]
    has_idle = any(lb == "idle" for lb, _ in scored)
    candidates = []
    for thr, mg, v in itertools.product(thrs, margins, votes_list):
        r = simulate(scored, labels, float(thr), mg, v, prof["update_s"])
        ok = r["wrong_ratio"] <= max_wrong and (not has_idle or r["idle_fp_per_min"] <= max_idle_fp)
        candidates.append((ok, r, float(thr), mg, v))
    feasible = [c for c in candidates if c[0]]
    pool = feasible or candidates
    # most detections first, then fewer errors, then faster
    key = (lambda c: (c[1]["detect_rate"], -c[1]["wrong_ratio"], -c[1]["first_latency_s"])) if feasible else \
          (lambda c: (-c[1]["wrong_ratio"] - (c[1]["idle_fp_per_min"] if has_idle else 0) / 10, c[1]["detect_rate"]))
    best = max(pool, key=key)
    return best, bool(feasible)


def main():
    p = argparse.ArgumentParser(description="Calibrate SSVEP decision rule from a recording")
    p.add_argument("recording")
    p.add_argument("--subject", default=None, help="Profile name to save (default: from the recording)")
    p.add_argument("--profile", default=None, help="Base profile (default: subject's / recording's)")
    p.add_argument("--windows", default="1,1.5,2,2.5,3,4", help="Window lengths (s) to evaluate")
    p.add_argument("--target-acc", type=float, default=0.90)
    p.add_argument("--max-wrong", type=float, default=0.05, help="Max share of wrong commands")
    p.add_argument("--max-idle-fp", type=float, default=1.0, help="Max false triggers per minute while idle")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args()

    path = Path(args.recording)
    rec = load_recording(path)
    meta = rec["meta"]
    subject = args.subject or meta.get("subject", "operator")
    prof = load_profile(args.profile or (subject if (Path(__file__).parent / "profiles" / f"{subject}.json").exists()
                                         else meta.get("profile", "default")))
    prof["freqs"] = {k: float(v) for k, v in meta["freqs"].items()}
    labels = [lb for lb in LABELS if lb in prof["freqs"]]
    freqs = [prof["freqs"][lb] for lb in labels]
    fs = rec["fs"]
    print(f"\n=== {path.name}: {rec['data'].shape[1] / fs:.0f}s @ {fs} Hz, subject '{subject}', "
          f"targets {dict(zip(labels, freqs))} ===")

    # 1. channels
    print("\n[1] Channel quality")
    chans = channel_report(rec)
    for r in chans:
        print(f"  {r['channel']:>4}: std {r['std_uV']:9.1f} uV  ptp {r['ptp_uV']:10.1f} uV  {r['status']}")
    usable = [c for c in prof["channels"] if c in rec["ch_names"] and
              next(r for r in chans if r["channel"] == c)["status"] != "DEAD/RAILED"]
    if not usable:
        raise SystemExit(f"None of the SSVEP channels {prof['channels']} is usable - check the headset.")
    if usable != prof["channels"]:
        print(f"  -> using {usable} instead of {prof['channels']}")
        prof["channels"] = usable
    ch_idx = [rec["ch_names"].index(c) for c in usable]

    eps = epochs_of(rec)
    stim_s = meta.get("stim_s", 5.0)

    # 2. window length
    print("\n[2] Accuracy (argmax) vs window length")
    per_window = {}
    for wlen in [float(x) for x in args.windows.split(",")]:
        if wlen + ONSET_SKIP_S > stim_s:
            continue
        scored = score_epochs(rec, eps, ch_idx, labels, freqs, prof, wlen)
        acc, conf = accuracy(scored, labels)
        per_window[wlen] = (scored, acc, conf)
        print(f"  window {wlen:3.1f}s: accuracy {acc * 100:5.1f}%")
    if not per_window:
        raise SystemExit("No STIM epochs found in the recording.")
    good = [w for w, (_, a, _) in per_window.items() if a >= args.target_acc]
    wsel = min(good) if good else max(per_window, key=lambda w: (per_window[w][1], -w))
    scored, acc, conf = per_window[wsel]
    print(f"  -> window {wsel}s ({acc * 100:.1f}%)" + ("" if good else
          f"  [below target {args.target_acc * 100:.0f}% - consider other frequencies / check electrodes]"))
    print("\n  Confusion matrix (rows = true, cols = predicted):")
    print("           " + "".join(f"{lb:>9}" for lb in labels))
    for lb, row in zip(labels, conf):
        print(f"  {lb:>8} " + "".join(f"{n:9d}" for n in row))
    per_class = {lb: float(row[i] / row.sum()) if row.sum() else 0.0 for i, (lb, row) in enumerate(zip(labels, conf))}
    best_cls = max(per_class, key=per_class.get)
    print("  Per-target accuracy: " + ", ".join(f"{lb} {v * 100:.0f}%" for lb, v in per_class.items()))
    if best_cls != "forward":
        print(f"  Hint: '{best_cls}' ({prof['freqs'][best_cls]:g} Hz) is the most reliable target; FORWARD is used "
              f"most, consider swapping their frequencies in the profile.")

    # 3. decision rule
    print("\n[3] Decision rule search (replaying the online rule per trial)")
    (ok, res, thr, mg, v), feasible = search_rule(scored, labels, prof, args.max_wrong, args.max_idle_fp)
    print(f"  threshold {thr:.4f}  margin {mg:.3f}  votes {v}")
    print(f"  detected {res['detect_rate'] * 100:.0f}% of trials, first command after {res['first_latency_s']:.2f}s, "
          f"wrong commands {res['wrong_ratio'] * 100:.1f}%, idle false triggers {res['idle_fp_per_min']:.2f}/min")
    if not feasible:
        print("  [WARN] No setting met the error limits - picked the safest one. Record again or change frequencies.")

    # 4. alpha
    print("\n[4] Eyes closed vs open (alpha ratio on O1/O2)")
    occ = [rec["ch_names"].index(c) for c in ("O1", "O2") if c in rec["ch_names"]]
    alpha = {"eyes_closed": [], "eyes_open": []}
    data = rec["data"][occ].astype(np.float64)
    for kind, _, s, e in eps:
        if kind in alpha:
            for a in range(s + fs, e - 2 * fs + 1, fs // 2):
                alpha[kind].append(alpha_ratio(data[:, a:a + 2 * fs], fs))
    alpha_res = {}
    if alpha["eyes_closed"] and alpha["eyes_open"]:
        c, o = np.array(alpha["eyes_closed"]), np.array(alpha["eyes_open"])
        cut = (np.median(c) + np.median(o)) / 2
        sep = ((c > cut).sum() + (o <= cut).sum()) / (len(c) + len(o))
        alpha_res = {"closed_median": float(np.median(c)), "open_median": float(np.median(o)),
                     "threshold": float(cut), "separation": float(sep)}
        print(f"  closed {np.median(c):.2f} vs open {np.median(o):.2f}  -> threshold {cut:.2f}, "
              f"separable {sep * 100:.0f}% of 2s windows")
    else:
        print("  (no eyes blocks in this recording)")

    # 5. save
    prof.update({"name": subject, "window_s": wsel, "score_threshold": round(thr, 4), "margin": mg, "votes": v})
    if alpha_res:
        prof["alpha_threshold"] = round(alpha_res["threshold"], 4)
    report = {"recording": path.name, "subject": subject, "channels": chans,
              "accuracy_by_window": {str(w): a for w, (_, a, _) in per_window.items()},
              "window_s": wsel, "confusion": conf.tolist(), "labels": labels, "per_class": per_class,
              "rule": {"threshold": thr, "margin": mg, "votes": v, **res, "met_limits": feasible},
              "alpha": alpha_res}
    rep_path = path.with_name(path.stem + "_calib.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Report: {rep_path}")
    if not args.no_save:
        print(f"[OK] Profile saved: {save_profile(prof, subject)}")
        print(f"     Drive: python -m final.ssvep_car --profile {subject}")


if __name__ == "__main__":
    main()
