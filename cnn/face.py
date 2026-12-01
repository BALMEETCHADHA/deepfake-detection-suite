"""MTCNN face detection and cropping (facenet-pytorch)."""
from __future__ import annotations
from PIL import Image

_mtcnn = None
MIN_PROB = 0.95
MARGIN = 1.3          # crop side = 1.3 x face size: keeps the face boundary, where face-swaps leave traces


def get_mtcnn():
    global _mtcnn
    if _mtcnn is None:
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise RuntimeError("MTCNN missing. Run: pip install facenet-pytorch --no-deps") from exc
        import torch
        _mtcnn = MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu", min_face_size=40)
    return _mtcnn


def square_box(box, width, height, margin=MARGIN):
    x1, y1, x2, y2 = box
    side = min(max(x2 - x1, y2 - y1) * margin, width, height)
    left = min(max((x1 + x2) / 2 - side / 2, 0), width - side)
    top = min(max((y1 + y2) / 2 - side / 2, 0), height - side)
    return int(left), int(top), int(left + side), int(top + side)


def crop_face(img: Image.Image):
    """-> (largest face crop, True) or (the whole image, False)."""
    scale = min(1.0, 1280 / max(img.size))     # large phone photos are detected on a smaller copy
    small = img if scale == 1 else img.resize((int(img.width * scale), int(img.height * scale)))
    boxes, probs = get_mtcnn().detect(small)
    if boxes is None:
        return img, False
    good = [b for b, p in zip(boxes, probs) if p is not None and p >= MIN_PROB]
    if not good:
        return img, False
    best = max(good, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])) / scale
    return img.crop(square_box(best, *img.size)), True
