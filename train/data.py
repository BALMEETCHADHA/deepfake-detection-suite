"""Finding labelled files and splitting them WITHOUT leakage. No torch needed."""
from __future__ import annotations
import hashlib, os, random, re
from collections import defaultdict


def scan(root: str, classes: tuple, exts: tuple) -> list:
    """root/<class>/<source>/.../file  ->  [{path, label, source}]. label 1 = second class (fake/forged)."""
    items = []
    for label, cls in enumerate(classes):
        base = os.path.join(root, cls)
        for folder, _, files in os.walk(base):
            rel = os.path.relpath(folder, base)
            source = f"{cls}/{'general' if rel == '.' else rel.split(os.sep)[0]}"
            items += [{"path": os.path.join(folder, f), "label": label, "source": source}
                      for f in sorted(files) if f.lower().endswith(exts)]
    return items


def identity_keys(path: str) -> list:
    """FaceForensics++ names: 048.mp4 is person 048; 048_029.mp4 swaps 048 and 029. Those must share a split."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = re.match(r"^(\d{3})(?:_(\d{3}))?(?:$|[_-](?:frame|f)[_-]?\d+$)", stem)
    if m:
        return ["ffpp:" + g for g in m.groups() if g]
    # name__part3 / name_frame12 / name_chunk2 are pieces of one recording
    return ["file:" + os.path.dirname(path) + "/" + re.sub(r"(__.*|[_-](frame|chunk|part|seg)[_-]?\d+)$", "", stem, flags=re.I)]


def content_hash(path: str):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def duplicates(items: list) -> list:
    """Groups of items whose files are byte-for-byte identical (whatever their names are)."""
    seen = defaultdict(list)
    for it in items:
        h = content_hash(it["path"])
        if h:
            seen[h].append(it)
    return [g for g in seen.values() if len(g) > 1]


def split(items: list, seed: int = 42, fractions=(0.7, 0.15, 0.15)) -> list:
    """Adds item['split']. Linked files stay together; every source appears in train, val and test."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        keys = identity_keys(it["path"])
        for k in keys[1:]:
            parent[find(k)] = find(keys[0])
    copies = duplicates(items)
    for g in copies:
        if len({i["label"] for i in g}) > 1:
            raise SystemExit("The same file is in two different classes. Fix this first:\n  " + "\n  ".join(i["path"] for i in g))
        for it in g[1:]:
            parent[find(identity_keys(it["path"])[0])] = find(identity_keys(g[0]["path"])[0])
    if copies:
        print(f"WARNING: {sum(len(g) - 1 for g in copies)} extra copies of files found. They add no information; "
              "copies are kept in the same split.")
    groups = defaultdict(list)
    for it in items:
        groups[find(identity_keys(it["path"])[0])].append(it)
    buckets = defaultdict(list)
    for g in groups.values():
        buckets[max((i["source"] for i in g), key=lambda s: (s.startswith("fake"), s))].append(g)
    rng = random.Random(seed)
    for name in sorted(buckets):
        gs = sorted(buckets[name], key=lambda g: g[0]["path"])
        rng.shuffle(gs)
        n = len(gs)
        n_val = max(1, round(n * fractions[1])) if n >= 3 else 0
        n_test = max(1, round(n * fractions[2])) if n >= 3 else 0
        for i, g in enumerate(gs):
            s = "val" if i < n_val else "test" if i < n_val + n_test else "train"
            for it in g:
                it["split"] = s
    return items


def sample_weights(items: list) -> list:
    """Real and fake are drawn equally often. Small sources (your phone files) get a boost (square-root balancing)."""
    count = defaultdict(int)
    for i in items:
        count[(i["label"], i["source"])] += 1
    mass = defaultdict(float)
    for (label, _), n in count.items():
        mass[label] += n ** 0.5
    return [count[(i["label"], i["source"])] ** -0.5 / mass[i["label"]] for i in items]


def check(items: list, min_per_class=(20, 4, 4)):
    for s, need in zip(("train", "val", "test"), min_per_class):
        for label in (0, 1):
            n = sum(i["split"] == s and i["label"] == label for i in items)
            if n < need:
                raise SystemExit(f"Not enough data: split '{s}' class {label} (0=real, 1=fake) has {n}, needs {need}. "
                                 "Add more separate files (see README, 'How much data').")


def main():
    """python -m train.data  -> how many DIFFERENT files you have and where each source lands (same split as training)."""
    from cnn import media
    for kind in ("image", "audio"):
        items = scan(f"data/{kind}", ("real", "fake"), media.IMG_EXT if kind == "image" else media.AUD_EXT)
        if kind == "image":
            for v in scan("data/video", ("real", "fake"), media.VID_EXT):
                items.append({**v, "source": "video:" + v["source"]})
        print(f"\n=== {kind} training data ===")
        if not items:
            print("no files")
            continue
        for g in duplicates(items):
            print("identical files:", *[i["path"] for i in g], sep="\n  ")
        split(items)
        print(f"{'source':32s}{'files':>7s}{'different':>11s}{'train':>7s}{'val':>5s}{'test':>6s}")
        for src in sorted({i["source"] for i in items}):
            rows = [i for i in items if i["source"] == src]
            n = {k: sum(i["split"] == k for i in rows) for k in ("train", "val", "test")}
            print(f"{src:32s}{len(rows):7d}{len({content_hash(i['path']) for i in rows}):11d}"
                  f"{n['train']:7d}{n['val']:5d}{n['test']:6d}")


if __name__ == "__main__":
    main()
