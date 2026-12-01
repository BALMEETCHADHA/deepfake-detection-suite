"""python heldout.py  -> keeps only files the models did NOT train on (and did not validate on) from your eval_all_*.csv.
Uses the test_files list saved at training time, so run it before retraining or changing data/."""
import csv, json, os
from train.evaluate import summarise


def norm(p):
    return os.path.normcase(os.path.normpath(p.replace("\\", "/")))


def main():
    for name, report in [("image", "image"), ("video", "image"), ("audio", "audio")]:
        table, rep = f"eval_all_{name}.csv", f"models/{report}_cnn_report.json"
        if not (os.path.isfile(table) and os.path.isfile(rep)):
            print(f"{name}: missing {table} or {rep}")
            continue
        with open(rep, encoding="utf-8") as f:
            test = {norm(p) for p in json.load(f)["test_files"]}
        with open(table, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if norm(r["path"]) in test]
        print(f"\n=== {name}: held-out test files only ({len(rows)} files) ===")
        for source, v in sorted(summarise(rows).items()):
            print(f"{source:28s} n={v['n']:4d} correct={v['correct']:4d} wrong={v['wrong']:4d} "
                  f"uncertain={v['uncertain']:4d} -> {100 * v['correct'] / v['n']:.1f}% correct")


if __name__ == "__main__":
    main()
