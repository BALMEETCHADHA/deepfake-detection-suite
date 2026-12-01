"""python check_leak.py  -> which final_test files were listed in data/ in your 27 Nov evaluation CSVs (matched by file name).
Reads only; it changes nothing."""
import csv, os

old = {}
for table in ("eval_all_image.csv", "eval_all_video.csv", "eval_all_audio.csv"):
    if not os.path.isfile(table):
        print("missing", table)
        continue
    with open(table, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = r["path"].replace("\\", "/")
            old[os.path.basename(p).lower()] = p

for kind in ("image", "video", "audio"):
    for label in ("real", "fake"):
        folder = os.path.join("final_test", kind, label)
        files = [f for _, _, fs in os.walk(folder) for f in fs if f.lower() != "desktop.ini"]
        hits = [f for f in files if f.lower() in old]
        print(f"final_test/{kind}/{label}: {len(files)} files, {len(hits)} were in data/ before")
        for f in hits[:3]:
            print(f"    e.g. {f}   (was {old[f.lower()]})")

print("\ndata/ now:")
for sub in ("image/real/phone", "image/fake/gemini", "video/real/phone", "video/fake/gemini"):
    d = os.path.join("data", *sub.split("/"))
    print(f"  data/{sub}: {sum(len(fs) for _, _, fs in os.walk(d))} files")
