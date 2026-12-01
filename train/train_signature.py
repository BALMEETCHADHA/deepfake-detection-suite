"""Train the Siamese signature CNN. Data: data/signature/genuine and data/signature/forged (CEDAR works directly).
Signer id comes from the file name (original_12_3.png -> signer 12) or from a per-signer sub-folder.
    python -m train.train_signature
"""
from __future__ import annotations
import argparse, copy, json, os, random, re
import numpy as np

from cnn import media, models, scoring
from train import data as D


def signer_of(path: str, root: str) -> str:
    rel = os.path.relpath(path, root).split(os.sep)
    nums = re.findall(r"\d+", os.path.splitext(rel[-1])[0])
    if len(rel) > 2:                      # genuine/<signer>/file
        return rel[1]
    if len(nums) >= 2:
        return str(int(nums[-2]))
    raise SystemExit(f"Cannot find the signer id in '{path}'. Name files like original_12_3.png "
                     "or use genuine/<signer>/ and forged/<signer>/ folders.")


def split_signers(signers: list, seed: int) -> dict:
    s = sorted(signers)
    random.Random(seed).shuffle(s)
    n = max(2, round(len(s) * 0.15))
    return {"val": s[:n], "test": s[n:2 * n], "train": s[2 * n:]}


def eval_pairs(by_signer: dict, signers: list, seed: int) -> list:
    """(a, b, label): label 0 = b genuine, 1 = b is a skilled forgery of a's owner. Balanced."""
    rng, pairs = random.Random(seed), []
    for s in signers:
        g, f = by_signer[s]["genuine"], by_signer[s]["forged"]
        pos = [(a, b, 0) for i, a in enumerate(g) for b in g[i + 1:]]
        neg = [(a, b, 1) for a in g for b in f]
        n = min(len(pos), len(neg), 150)
        pairs += rng.sample(pos, n) + rng.sample(neg, n)
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/signature")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    import torch
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    by_signer, cache = {}, {}
    for it in D.scan(args.data, ("genuine", "forged"), media.IMG_EXT):
        try:
            cache[it["path"]] = media.signature_image(it["path"])
        except Exception as exc:
            print("skipped", it["path"], exc)
            continue
        kind = ("genuine", "forged")[it["label"]]
        by_signer.setdefault(signer_of(it["path"], args.data), {"genuine": [], "forged": []})[kind].append(it["path"])
    usable = [s for s, v in by_signer.items() if len(v["genuine"]) >= 3 and len(v["forged"]) >= 2]
    if len(usable) < 10:
        raise SystemExit(f"Need at least 10 signers with 3+ genuine and 2+ forged signatures; found {len(usable)}. Use CEDAR.")
    parts = split_signers(usable, args.seed)
    print({k: len(v) for k, v in parts.items()}, "signers")

    def tensor(paths, train=False):
        ims = []
        for p in paths:
            im = cache[p]
            if train:
                im = im.rotate(random.uniform(-6, 6), fillcolor=(255, 255, 255), translate=(random.randint(-8, 8), random.randint(-8, 8)))
            ims.append(im)
        return models.image_tensor(ims).to(device)

    def distances(net, pairs):
        net.eval()
        paths = sorted({p for a, b, _ in pairs for p in (a, b)})
        with torch.no_grad():
            emb = {}
            for i in range(0, len(paths), 32):
                for p, e in zip(paths[i:i + 32], net(tensor(paths[i:i + 32])).cpu().numpy()):
                    emb[p] = e
        return np.array([np.linalg.norm(emb[a] - emb[b]) for a, b, _ in pairs])

    net = models.build("signature", pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    val, test = eval_pairs(by_signer, parts["val"], args.seed), eval_pairs(by_signer, parts["test"], args.seed)
    yv = [p[2] for p in val]
    best, state, stale = -1, None, 0
    for epoch in range(args.epochs):
        net.train()
        for _ in range(args.steps):
            anchors, pos, neg = [], [], []
            for s in random.choices(parts["train"], k=12):
                a, b = random.sample(by_signer[s]["genuine"], 2)
                other = random.choice([x for x in parts["train"] if x != s])
                anchors.append(a); pos.append(b)
                neg.append(random.choice(by_signer[s]["forged"] if random.random() < 0.8 else by_signer[other]["genuine"]))
            e = net(tensor(anchors + pos + neg, True))
            ea, ep, en = e.chunk(3)
            loss = torch.nn.functional.triplet_margin_loss(ea, ep, en, margin=0.4)
            opt.zero_grad(); loss.backward(); opt.step()
        a = scoring.auc(yv, distances(net, val))
        print(f"epoch {epoch + 1}: val AUC {a:.4f}", flush=True)
        if a > best:
            best, state, stale = a, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= 5:
                break
    net.load_state_dict(state)
    # distances only span 0..2, so scale them before fitting the temperature (min 0.5 in these units)
    dv = distances(net, val)
    t10, T10 = scoring.fit_threshold_temperature(dv * 10, yv)
    threshold, temperature = t10 / 10, T10 / 10
    rep = scoring.report([p[2] for p in test], distances(net, test), threshold)
    os.makedirs(models.MODEL_DIR, exist_ok=True)
    out = os.path.join(models.MODEL_DIR, "signature_cnn.pt")
    meta = {"threshold": threshold, "temperature": temperature, "test": rep}
    torch.save({"kind": "signature", "preproc_version": models.PREPROC_VERSION, "meta": meta,
                "state": {k: v.cpu() for k, v in net.state_dict().items()}}, out)
    json.dump(meta, open(out.replace(".pt", "_report.json"), "w"), indent=2)
    print("TEST on signers never seen in training:", json.dumps(rep, indent=2), "\nSaved", out)


if __name__ == "__main__":
    main()
