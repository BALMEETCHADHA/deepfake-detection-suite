"""Measure the LIVE detector on new files never used in training.
    python -m train.evaluate image my_test      # my_test/real/..., my_test/fake/...   (also: audio, video, document)
    python -m train.evaluate signature my_sigs  # my_sigs/<signer>/reference/, genuine/, forged/
"""
from __future__ import annotations
import argparse, csv, os
from collections import defaultdict
from cnn import detectors, media
from train import data as D


def summarise(rows):
    out = defaultdict(lambda: {"n": 0, "correct": 0, "wrong": 0, "uncertain": 0})
    for r in rows:
        key = "uncertain" if r["verdict"] == "UNCERTAIN" else "correct" if r["verdict"] == r["truth"] else "wrong"
        for s in (r["source"], "ALL " + r["truth"]):
            out[s]["n"] += 1
            out[s][key] += 1
    return dict(out)


def signature_cases(folder: str) -> list:
    """<folder>/<signer>/{reference,genuine,forged}/ -> test cases. References are never used as test files."""
    cases = []
    for signer in sorted(os.listdir(folder)):
        def files(sub):
            d = os.path.join(folder, signer, sub)
            return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(media.IMG_EXT)] if os.path.isdir(d) else []
        refs = files("reference")
        if not refs:
            continue
        for sub, truth in (("genuine", "GENUINE"), ("forged", "FORGED")):
            cases += [{"path": p, "refs": refs, "truth": truth, "source": f"signature/{sub}"} for p in files(sub)]
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["image", "audio", "video", "document", "signature"])
    ap.add_argument("folder")
    ap.add_argument("--csv", default="evaluation.csv")
    a = ap.parse_args()
    det = {"image": detectors.ImageDetector, "audio": detectors.AudioDetector, "video": detectors.VideoDetector,
           "document": detectors.DocumentDetector, "signature": detectors.SignatureDetector}[a.kind]()
    owner = det.image if a.kind in ("video", "document") else det
    if owner.model is None:
        raise SystemExit(owner.problem)
    if a.kind == "signature":
        cases = signature_cases(a.folder)
    else:
        exts = {"image": media.IMG_EXT, "audio": media.AUD_EXT, "video": media.VID_EXT,
                "document": (".pdf", ".docx", ".pptx")}[a.kind]
        cases = [{**it, "truth": ("REAL", "FAKE")[it["label"]]} for it in D.scan(a.folder, ("real", "fake"), exts)]
    rows = []
    for it in cases:
        try:
            r = det.compare(it["refs"], it["path"]) if a.kind == "signature" else det.predict(it["path"])
        except Exception as exc:
            print("error", it["path"], exc)
            continue
        rows.append({"path": it["path"], "source": it["source"], "truth": it["truth"],
                     "verdict": r.verdict, "fake_pct": r.confidence_fake_pct})
    if not rows:
        raise SystemExit("No files found. See the folder layout at the top of train/evaluate.py")
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for s, v in sorted(summarise(rows).items()):
        print(f"{s:30s} n={v['n']:4d} correct={v['correct']:4d} wrong={v['wrong']:4d} uncertain={v['uncertain']:4d} "
              f"-> {100 * v['correct'] / v['n']:.1f}% correct")
    print("Per-file results:", a.csv)


if __name__ == "__main__":
    main()
