"""Loading and preprocessing. Training AND prediction both use these functions, so they always match."""
from __future__ import annotations
import os, shutil, subprocess
import numpy as np
from PIL import Image, ImageOps

SR = 16000
CLIP_SEC = 4.0
N_FFT, HOP, N_MELS = 512, 160, 64

IMG_EXT = (".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff")
AUD_EXT = (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".amr", ".3gp")
VID_EXT = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp")


def load_image(path_or_img) -> Image.Image:
    """RGB image with the phone's EXIF rotation applied (otherwise faces can be sideways)."""
    im = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    return ImageOps.exif_transpose(im).convert("RGB")


# ------------------------------------------------------------------ audio
def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def load_audio(path: str) -> np.ndarray:
    """Any audio file, or the soundtrack of a video -> 16 kHz mono float32. Empty array = no audio stream."""
    exe = ffmpeg_exe()
    if exe is None:
        raise RuntimeError("ffmpeg not found. Run: pip install imageio-ffmpeg")
    p = subprocess.run([exe, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    if p.returncode != 0:
        msg = p.stderr.decode(errors="ignore")
        if "does not contain any stream" in msg:
            return np.zeros(0, np.float32)
        raise ValueError("Could not decode audio: " + msg.strip()[-300:])
    return np.frombuffer(p.stdout, np.float32).copy()


def trim_silence(y: np.ndarray, top_db: float = 40.0, frame: int = 400) -> np.ndarray:
    if len(y) < frame or np.max(np.abs(y)) < 1e-4:
        return y[:0]
    n = len(y) // frame
    blocks = y[:n * frame].reshape(n, frame)
    rms = np.sqrt((blocks ** 2).mean(1) + 1e-12)
    return blocks[rms > rms.max() * 10 ** (-top_db / 20)].reshape(-1)


def audio_windows(y: np.ndarray, max_windows: int = 30) -> list:
    """4 s windows with 2 s hop. Short clips are repeated, not zero-padded (padding would become a clue)."""
    w = int(CLIP_SEC * SR)
    if len(y) == 0:
        return []
    if len(y) <= w:
        return [np.tile(y, int(np.ceil(w / len(y))))[:w]]
    starts = list(range(0, len(y) - w + 1, w // 2))
    if starts[-1] + w < len(y):
        starts.append(len(y) - w)
    if len(starts) > max_windows:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
    return [y[s:s + w] for s in starts]


def _mel_filters() -> np.ndarray:
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(20), mel(SR / 2), N_MELS + 2))
    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    fb = np.zeros((N_MELS, len(freqs)), np.float32)
    for i in range(N_MELS):
        lo, c, hi = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
    return fb


_FB = _mel_filters()


def logmel(y: np.ndarray) -> np.ndarray:
    """(64, frames) log-mel spectrogram, normalised per window so recording volume does not matter."""
    y = np.pad(y.astype(np.float32), N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, N_FFT)[::HOP] * np.hanning(N_FFT).astype(np.float32)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    m = np.log(_FB @ power.T + 1e-6)
    return ((m - m.mean()) / (m.std() + 1e-6)).astype(np.float32)


# ------------------------------------------------------------------ video
def video_frames(path: str, n: int) -> list:
    """Up to n frames spread over the whole video -> [(label, PIL image)]. Works when the frame count is unknown."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {os.path.basename(path)}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:                       # e.g. some webm recordings: count by decoding
        while cap.grab():
            total += 1
        cap.release()
        cap = cv2.VideoCapture(path)
    wanted = sorted(set(np.linspace(0, max(total - 1, 0), min(n, max(total, 1))).round().astype(int).tolist()))
    out, i = [], 0
    while wanted and cap.grab():         # sequential read: seeking is unreliable on many phone videos
        if i == wanted[0]:
            wanted.pop(0)
            ok, f = cap.retrieve()
            if ok:
                out.append((f"frame_{i:06d}", Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))))
        i += 1
    cap.release()
    return out


# ------------------------------------------------------------------ signature
def signature_image(img, size: int = 224) -> Image.Image:
    """Phone photo or scan -> clean black ink on white, cropped to the signature, padded square.
    Removes shadows and paper colour, so the CNN compares strokes and not lighting."""
    import cv2
    gray = np.array(load_image(img).convert("L"))
    scale = 1000 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    k = max(15, (min(gray.shape) // 8) | 1)
    paper = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), min(k, 99))
    flat = cv2.divide(gray, paper, scale=255)
    thr, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = ((flat <= min(thr, 220)) * 255).astype(np.uint8)
    count, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    for c in range(1, count):            # drop specks
        if stats[c, cv2.CC_STAT_AREA] < 12:
            ink[lab == c] = 0
    pts = cv2.findNonZero(ink)
    if pts is None or len(pts) < 50:
        raise ValueError("No signature strokes found. Use dark ink on plain light paper, filling most of the photo.")
    x, y, w, h = cv2.boundingRect(pts)
    ink = ink[y:y + h, x:x + w]
    side = int(max(w, h) * 1.1) + 2
    canvas = np.zeros((side, side), np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = ink
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return Image.fromarray(255 - canvas).convert("RGB")
