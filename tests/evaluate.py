"""Compare a processed project against the test song's ground truth (onset F1, 50 ms)."""
import json
import sys
from pathlib import Path

import mir_eval
import numpy as np


def f1(ref, est, drums=False):
    if not ref or not est:
        return 0.0, 0.0, 0.0
    ri = np.array([[n[0], n[1]] for n in ref])
    ei = np.array([[n[0], max(n[1], n[0] + 0.01)] for n in est])
    if drums:
        ps, rs, fs = [], [], []
        tot = 0
        for p in set(n[2] for n in ref):
            r = [n for n in ref if n[2] == p]
            e = [n for n in est if n[2] == p]
            m = mir_eval.util.match_events(np.array([n[0] for n in r]), np.array([n[0] for n in e]), 0.05) if e else []
            print(f"     drum {p}: ref {len(r)} est {len(e)} matched {len(m)}")
        rp = np.array([mir_eval.util.midi_to_hz(36)] * len(ref))
        ep = np.array([mir_eval.util.midi_to_hz(36)] * len(est))
        # pitch-specific match: encode drum note in pitch
        rp = mir_eval.util.midi_to_hz(np.array([n[2] for n in ref], float))
        ep = mir_eval.util.midi_to_hz(np.array([n[2] for n in est], float))
    else:
        rp = mir_eval.util.midi_to_hz(np.array([n[2] for n in ref], float))
        ep = mir_eval.util.midi_to_hz(np.array([n[2] for n in est], float))
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=0.05,
                                                                    offset_ratio=None)
    return p, r, f


def main(project_dir, truth_path):
    proj = json.load(open(Path(project_dir) / "project.json"))
    truth = json.load(open(truth_path))
    print(f"tempo: truth {truth['bpm']} detected {proj['rhythm']['bpm']:.2f}; "
          f"first downbeat truth {truth['first_downbeat']:.3f} grid {proj["rhythm"].get("first_downbeat", 0):.3f}")
    est = {p["name"]: p["notes"] for p in proj["parts"]}
    for name, ref in truth["parts"].items():
        best = None
        for en, notes in est.items():
            if (name == "drums") != (en == "drums"):
                continue
            res = f1(ref, notes, drums=name == "drums")
            if best is None or res[2] > best[1][2]:
                best = (en, res)
        if best is None:
            print(f"{name:7s}: no estimate")
            continue
        en, (p, r, f) = best
        print(f"{name:7s} <- {en:7s}: P {p:.3f} R {r:.3f} F1 {f:.3f}  ({len(ref)} ref / {len(est[en])} est)")
        if name == "drums":
            f1(ref, est[en], drums=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])


def pooled(project_dir, truth_path):
    proj = json.load(open(Path(project_dir) / "project.json"))
    truth = json.load(open(truth_path))
    ref = [n for k, v in truth["parts"].items() if k != "drums" for n in v]
    est = [n for p in proj["parts"] if p["name"] != "drums" for n in p["notes"]]
    p, r, f = f1(ref, est)
    offs = []
    for parts_key in truth["parts"]:
        for a, b, c, d in truth["parts"][parts_key]:
            pool = est if parts_key != "drums" else [n for p in proj["parts"] if p["name"] == "drums" for n in p["notes"]]
            cand = [x[0] - a for x in pool if x[2] == c and abs(x[0] - a) < 0.05]
            if cand:
                offs.append(min(cand, key=abs))
    offs = np.array(offs) * 1000
    print(f"ALL PITCHED: P {p:.3f} R {r:.3f} F1 {f:.3f} ({len(ref)} ref / {len(est)} est); "
          f"timing error median {np.median(offs):+.1f} ms, mean |err| {np.mean(np.abs(offs)):.1f} ms, p90 {np.percentile(np.abs(offs), 90):.1f} ms")


if __name__ == "__main__":
    pooled(sys.argv[1], sys.argv[2])
