"""One command: check files -> back up models -> train image, audio, signature -> evaluate everything in final_test/.
    python run_all.py              (check, train, evaluate)
    python run_all.py --check      (only check the files)
    python run_all.py --eval-only  (evaluate the current models, no training)
Logs, CSV results and model backups go to models/runs/<time>/ (git ignores models/).
"""
import argparse, os, re, shutil, subprocess, sys, time
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from cnn import media          # noqa: E402
from train import data as D    # noqa: E402

DOC_EXT = (".pdf", ".docx", ".pptx")
KNOWN = set(media.IMG_EXT + media.AUD_EXT + media.VID_EXT + DOC_EXT)


def all_files(folder):
    return [os.path.join(r, f) for r, _, fs in os.walk(folder) for f in fs
            if f.lower() not in ("desktop.ini", "thumbs.db", ".ds_store")]


def preflight():
    """-> (set of kinds that have usable final test files). Stops if test files are copies of training files."""
    if not hasattr(D, "content_hash"):
        raise SystemExit("STOP: train/data.py is the old version. Replace it with the updated data.py first.")
    if ".jfif" not in media.IMG_EXT:
        raise SystemExit("STOP: cnn/media.py does not accept .jfif files.")

    skipped = [p for p in all_files("data") + all_files("final_test") if os.path.splitext(p)[1].lower() not in KNOWN]
    if skipped:
        print(f"WARNING: {len(skipped)} files have unsupported types and are IGNORED:",
              dict(Counter(os.path.splitext(p)[1].lower() or "(none)" for p in skipped)))

    print("Checking for test files that are also in training data...", flush=True)
    train_hashes = {D.content_hash(p): p for p in all_files("data")}
    overlap = [(p, train_hashes[h]) for p in all_files("final_test") for h in [D.content_hash(p)] if h in train_hashes]
    if overlap:
        for test, train in overlap[:20]:
            print(f"  test : {test}\n  train: {train}\n")
        raise SystemExit(f"STOP: {len(overlap)} final_test files are exact copies of files in data/. A score on them "
                         "would be false. Replace them with files that were never in data/, then run again.")
    print("  no exact copies found (re-saved or related files cannot be detected: check those yourself)")

    ready = set()
    for kind, exts in (("image", media.IMG_EXT), ("audio", media.AUD_EXT), ("video", media.VID_EXT), ("document", DOC_EXT)):
        n = Counter(i["label"] for i in D.scan(f"final_test/{kind}", ("real", "fake"), exts))
        print(f"final_test/{kind}: {n[0]} real, {n[1]} fake")
        if n[0] + n[1]:
            ready.add(kind)
            if not (n[0] and n[1]):
                print(f"  WARNING: only one class. This cannot show how well {kind} detection separates real from fake.")

    folder = "final_test/signature"
    count = Counter()
    if os.path.isdir(folder):
        trained = set()
        for p in all_files("data/signature"):
            nums = re.findall(r"\d+", os.path.splitext(os.path.basename(p))[0])
            if len(nums) >= 2:
                trained.add(int(nums[-2]))
        for signer in sorted(os.listdir(folder)):
            have = {s: len([p for p in all_files(os.path.join(folder, signer, s)) if p.lower().endswith(media.IMG_EXT)])
                    for s in ("reference", "genuine", "forged")}
            print(f"final_test/signature/{signer}: {have}")
            if not have["reference"]:
                print("  WARNING: no reference signature, so this person is skipped.")
                continue
            count.update(genuine=have["genuine"], forged=have["forged"])
            if signer.isdigit() and int(signer) in trained:
                print("  WARNING: a signer with this number also appears in data/signature. If it is the same person, "
                      "remove them from one side.")
    if count["genuine"] + count["forged"]:
        ready.add("signature")
        if not (count["genuine"] and count["forged"]):
            print("  WARNING: signatures need BOTH genuine/ and forged/ test files for a meaningful result.")
    else:
        print("final_test/signature: nothing to test (needs <person>/reference plus genuine/ and forged/)")
    return ready


def run(args, log):
    line = "\n>>> python -m " + " ".join(args)
    print(line, flush=True)
    log.write(line + "\n")
    p = subprocess.Popen([sys.executable, "-u", "-m", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    for out in p.stdout:
        print(out, end="", flush=True)
        log.write(out)
    log.flush()
    return p.wait() == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args()
    ready = preflight()
    if a.check:
        return
    out = os.path.join("models", "runs", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(out, "old_models"))
    for f in os.listdir("models"):
        if f.endswith((".pt", "_report.json")):
            shutil.copy2(os.path.join("models", f), os.path.join(out, "old_models", f))
    status = {}
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
        failed = set()
        if not a.eval_only:
            for kind, cmd in [("image", ["train.train_cnn", "image"]), ("audio", ["train.train_cnn", "audio"]),
                              ("signature", ["train.train_signature"])]:
                ok = run(cmd, log)
                status[f"train {kind}"] = "ok" if ok else "FAILED"
                if not ok:
                    failed.add(kind)
        needs = {"image": {"image"}, "audio": {"audio"}, "video": {"image", "audio"},
                 "signature": {"signature"}, "document": {"image"}}
        for kind in ("image", "audio", "video", "signature", "document"):
            if kind not in ready:
                status[f"evaluate {kind}"] = "skipped (no test files)"
            elif needs[kind] & failed:
                status[f"evaluate {kind}"] = "skipped (training failed; an old model would give a misleading result)"
            else:
                ok = run(["train.evaluate", kind, f"final_test/{kind}", "--csv", os.path.join(out, f"{kind}_eval.csv")], log)
                status[f"evaluate {kind}"] = "ok" if ok else "FAILED"
        summary = "\n===== SUMMARY =====\n" + "\n".join(f"{k:22s} {v}" for k, v in status.items())
        print(summary)
        log.write(summary + "\n")
    print(f"\nEverything is saved in {out}  (send me log.txt)")


if __name__ == "__main__":
    main()
