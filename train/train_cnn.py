"""Train the image CNN or the audio CNN.
    python -m train.train_cnn image            # uses data/image/{real,fake} and data/video/{real,fake}
    python -m train.train_cnn audio            # uses data/audio/{real,fake}
"""
from __future__ import annotations
import argparse, copy, hashlib, io, json, os, random, sys
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from cnn import media, models, scoring, face
from train import data as D

CLASSES = ("real", "fake")


def _key(*parts):
    return hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()


def prepare_image(args, items, video_items):
    """MTCNN-crop every image and video frame once, into cache/. Video frames inherit their video's split."""
    os.makedirs(args.cache, exist_ok=True)
    out, bad = [], 0
    for n, it in enumerate(items + video_items):
        if n % 200 == 0:
            print(f"  preparing {n}/{len(items) + len(video_items)}", flush=True)
        is_video = it["path"].lower().endswith(media.VID_EXT)
        count = args.frames_per_video if is_video else 1
        names = [os.path.join(args.cache, _key(it["path"], os.path.getmtime(it["path"]), count, j) + ".png") for j in range(count)]
        marker = names[0] + ".done"
        if not os.path.isfile(marker):
            try:
                frames = [f for _, f in media.video_frames(it["path"], count)] if is_video else [media.load_image(it["path"])]
                made = 0
                for img in frames:
                    crop, found = face.crop_face(img)
                    if is_video and not found and made:       # keep face frames; non-face videos keep at least one
                        continue
                    if max(crop.size) > 384:
                        crop.thumbnail((384, 384))
                    crop.save(names[made])
                    made += 1
                open(marker, "w").write(str(made))
            except RuntimeError:
                raise
            except Exception as exc:
                bad += 1
                print(f"  skipped {it['path']}: {exc}")
                continue
        for p in names[:int(open(marker).read())]:
            out.append({**it, "cached": p, "source": ("video:" if is_video else "") + it["source"]})
    print(f"  {len(out)} samples ready, {bad} unreadable files skipped")
    return out


def prepare_audio(args, items):
    os.makedirs(args.cache, exist_ok=True)
    out = []
    for it in items:
        p = os.path.join(args.cache, _key(it["path"], os.path.getmtime(it["path"])) + ".npy")
        if not os.path.isfile(p):
            try:
                y = media.trim_silence(media.load_audio(it["path"]))[: media.SR * 120]
            except Exception as exc:
                print(f"  skipped {it['path']}: {exc}")
                continue
            np.save(p, y.astype(np.float32))
        if len(np.load(p, mmap_mode="r")) >= media.SR:
            out.append({**it, "cached": p})
    return out


def augment_image(im: Image.Image) -> Image.Image:
    """Applied to real AND fake, so compression, size or blur cannot become the shortcut for 'fake'."""
    if random.random() < 0.5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    w, h = im.size
    s = random.uniform(0.8, 1.0)
    x, y = random.randint(0, int(w * (1 - s))), random.randint(0, int(h * (1 - s)))
    im = im.crop((x, y, x + int(w * s), y + int(h * s)))
    if random.random() < 0.4:
        k = random.uniform(0.35, 0.9)
        im = im.resize((max(48, int(im.width * k)), max(48, int(im.height * k))), random.choice([Image.BILINEAR, Image.BICUBIC]))
    if random.random() < 0.2:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.5)))
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        if random.random() < 0.3:
            im = enh(im).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.2:
        a = np.asarray(im, np.float32) + np.random.normal(0, random.uniform(1, 6), (im.height, im.width, 3))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if random.random() < 0.7:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=random.randint(35, 95))
        im = Image.open(buf).convert("RGB")
    return im


def augment_wave(y: np.ndarray) -> np.ndarray:
    if random.random() < 0.4:                       # band-limit, like calls / messaging apps
        spec = np.fft.rfft(y)
        spec[int(len(spec) * random.uniform(0.45, 0.95)):] = 0
        y = np.fft.irfft(spec, len(y)).astype(np.float32)
    if random.random() < 0.5:                       # background noise
        rms = np.sqrt(np.mean(y ** 2)) + 1e-9
        y = y + np.random.normal(0, rms * 10 ** (-random.uniform(15, 40) / 20), len(y)).astype(np.float32)
    return y.astype(np.float32)


def make_dataset(kind, items, train):
    import torch

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            it = items[i]
            if kind == "image":
                im = Image.open(it["cached"]).convert("RGB")
                x = models.image_tensor([augment_image(im) if train else im])[0]
            else:
                windows = media.audio_windows(np.load(it["cached"]))
                w = random.choice(windows) if train else windows[len(windows) // 2]
                m = media.logmel(augment_wave(w) if train else w)
                if train and random.random() < 0.5:     # SpecAugment
                    f, t = random.randint(0, 55), random.randint(0, m.shape[1] - 40)
                    m[f:f + random.randint(1, 8), :] = 0
                    m[:, t:t + random.randint(1, 40)] = 0
                x = models.audio_tensor([m])[0]
            return x, torch.tensor(float(it["label"]))

    return DS()


def predict_items(net, kind, items, device, batch):
    """Logits for evaluation. Audio uses the median over all windows, exactly like the live detector."""
    import torch
    net.eval()
    with torch.no_grad():
        if kind == "image":
            loader = torch.utils.data.DataLoader(make_dataset(kind, items, False), batch_size=batch)
            return np.concatenate([net(x.to(device))[:, 0].cpu().numpy() for x, _ in loader])
        out = []
        for it in items:
            mels = [media.logmel(w) for w in media.audio_windows(np.load(it["cached"]))]
            out.append(float(np.median(net(models.audio_tensor(mels).to(device))[:, 0].cpu().numpy())))
        return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["image", "audio"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="do not start from ImageNet weights (much weaker)")
    args = ap.parse_args()
    args.cache = args.cache or os.path.join("cache", args.kind)

    import torch
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exts = media.IMG_EXT if args.kind == "image" else media.AUD_EXT
    items = D.scan(os.path.join(args.data, args.kind), CLASSES, exts)
    videos = D.scan(os.path.join(args.data, "video"), CLASSES, media.VID_EXT) if args.kind == "image" else []
    if not items and not videos:
        raise SystemExit(f"No files found. Put them in {args.data}/{args.kind}/real/... and .../fake/...")
    D.split(items + videos, args.seed)
    items = prepare_image(args, items, videos) if args.kind == "image" else prepare_audio(args, items)
    D.check(items)
    parts = {s: [i for i in items if i["split"] == s] for s in ("train", "val", "test")}
    for s, p in parts.items():
        print(f"{s}: {sum(i['label'] == 0 for i in p)} real, {sum(i['label'] == 1 for i in p)} fake")

    net = models.build(args.kind, pretrained=not args.no_pretrained).to(device)
    head = "classifier" if args.kind == "image" else "fc"
    sampler = torch.utils.data.WeightedRandomSampler(D.sample_weights(parts["train"]), len(parts["train"]))
    loader = torch.utils.data.DataLoader(make_dataset(args.kind, parts["train"], True), batch_size=args.batch,
                                         sampler=sampler, num_workers=2 if sys.platform.startswith("linux") else 0,  # local Dataset class cannot be pickled on Windows
                                          drop_last=len(parts["train"]) > args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    yv = np.array([i["label"] for i in parts["val"]])
    best, best_state, stale = -1e9, None, 0
    warm = 0 if args.no_pretrained else 1
    for epoch in range(args.epochs):
        for name, p in net.named_parameters():
            p.requires_grad = epoch >= warm or name.startswith(head)
        net.train()
        total = 0.0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(net(x.to(device))[:, 0], y.to(device))
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        zv = predict_items(net, args.kind, parts["val"], device, args.batch)
        a = scoring.auc(yv, zv)
        pv = np.clip(scoring.sigmoid(zv), 1e-6, 1 - 1e-6)
        val_loss = float(-np.mean(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)))
        score = a - 0.05 * val_loss
        print(f"epoch {epoch + 1}: train loss {total / max(len(loader), 1):.3f}  val AUC {a:.4f}  val loss {val_loss:.3f}", flush=True)
        if score > best:
            best, best_state, stale = score, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= 5:
                break
    net.load_state_dict(best_state)
    threshold, temperature = scoring.fit_threshold_temperature(predict_items(net, args.kind, parts["val"], device, args.batch), yv)
    test = parts["test"]
    rep = scoring.report([i["label"] for i in test], predict_items(net, args.kind, test, device, args.batch),
                         threshold, [i["source"] for i in test])
    meta = {"threshold": threshold, "temperature": temperature, "test": rep}
    os.makedirs(models.MODEL_DIR, exist_ok=True)
    out = os.path.join(models.MODEL_DIR, f"{args.kind}_cnn.pt")
    torch.save({"kind": args.kind, "preproc_version": models.PREPROC_VERSION, "meta": meta,
                "state": {k: v.cpu() for k, v in net.state_dict().items()}}, out)
    json.dump({**meta, "test_files": sorted({i["path"] for i in test})},
              open(out.replace(".pt", "_report.json"), "w"), indent=2)
    print("\nTEST (files never used in training):")
    print(json.dumps(rep, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
