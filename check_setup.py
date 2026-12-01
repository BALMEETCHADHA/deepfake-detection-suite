"""python check_setup.py  -> what is installed, which models are trained, how many files you have."""
import importlib
from cnn import media, models
from train import data as D

print("Libraries")
for m in ["torch", "torchvision", "facenet_pytorch", "cv2", "PIL", "numpy", "scipy", "pymupdf", "fastapi", "uvicorn", "multipart"]:
    try:
        importlib.import_module(m)
        print("  ok     ", m)
    except Exception as e:
        print("  MISSING", m, f"({type(e).__name__})")
print("  ffmpeg:", media.ffmpeg_exe() or "MISSING")
print("Trained models")
for k in ("image", "audio", "signature"):
    m, why = models.load(k)
    print(f"  {k}: " + (f"ok, test {m.meta['test']}" if m else why))
print("Data (files per source)")
for kind, classes, exts in [("image", ("real", "fake"), media.IMG_EXT), ("video", ("real", "fake"), media.VID_EXT),
                            ("audio", ("real", "fake"), media.AUD_EXT), ("signature", ("genuine", "forged"), media.IMG_EXT)]:
    items = D.scan(f"data/{kind}", classes, exts)
    counts = {}
    for i in items:
        counts[i["source"]] = counts.get(i["source"], 0) + 1
    print(f"  {kind}: {counts or 'none'}")
