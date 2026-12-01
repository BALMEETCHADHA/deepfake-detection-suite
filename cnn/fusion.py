"""
video_fusion.py
----------------
How the video verdict is built from its pieces: sampled FACE frames, the AUDIO track, audio-visual sync, flicker.

WHY IT WAS REWRITTEN (fakes passing as real)
  Old rule: fake% = 0.75 * visual + 0.25 * audio. The frame model only knows one kind of fake, so for most fakes the
  visual score sits near 20-40; a cloned voice scoring 99% FAKE moved the total by ~20 points and the video stayed
  REAL. Averaging is the wrong rule when each modality catches a DIFFERENT kind of fake: one confident modality is
  real evidence, a quiet one is only absence of evidence.

DEFAULT RULE (no training data needed)
  1. logit-space weighted mean of the available modalities (visual, audio)       -> baseline
  2. EVIDENCE FLOOR: confident FAKE frames (>= STRONG) make the video FAKE even if the audio sounds real (face
     swaps keep the original voice). Confident FAKE audio does the same unless the frames are clearly real
     (< 25), in which case the call is held at UNCERTAIN, never REAL.
  3. audio-visual sync below the cut-off adds a small nudge (heuristic, never decisive).

LEARNED RULE (recommended once you have labelled videos)
  python 06_dataset_and_evaluation/tune_video_fusion.py --details videos_details.csv --write-fusion
  writes calibration/video_fusion.json (logistic regression over the same pieces, cross-validated); when that file
  exists it replaces the default rule automatically. Env VIDEO_FUSION=default forces the default rule.
"""
from __future__ import annotations
import json
import math
import os
from typing import Dict, Optional, Tuple

SUITE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FUSION_FILE = os.path.join(SUITE_ROOT, "calibration", "video_fusion.json")

STRONG = 85.0               # a modality this sure of FAKE counts as real evidence on its own
OTHER_NOT_REAL = 25.0       # fake audio needs the picture not to be clearly real (below this)
FLOOR_FAKE_PCT = 62.0       # result when the floor applies (FAKE verdict needs > 53 with the default band)
W_VISUAL, W_AUDIO = 0.5, 0.5
SYNC_BAD_BELOW = 0.05       # correlation under this = no mouth/voice relationship
SYNC_NUDGE = 6.0            # points toward fake, at most

# measurements the learned rule may use (columns of the --details CSV)
LEARNED_FEATURES = ["visual_score", "mean_frame_fake", "max_frame_fake", "frac_frames_over_50",
                    "audio_fake_pct", "av_sync_corr", "flicker_std"]


def _logit(p: float) -> float:
    p = min(max(p / 100.0, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid_pct(z: float) -> float:
    return 100.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def load_learned() -> Optional[dict]:
    if os.environ.get("VIDEO_FUSION", "").lower() == "default":
        return None
    p = os.environ.get("VIDEO_FUSION_FILE") or FUSION_FILE
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            j = json.load(f)
        assert {"features", "mean", "scale", "coef", "intercept"} <= set(j)
        return j
    except Exception:
        return None


def fuse_learned(m: Dict[str, Optional[float]], j: dict) -> Optional[float]:
    z = float(j["intercept"])
    for name, mu, sd, c in zip(j["features"], j["mean"], j["scale"], j["coef"]):
        v = m.get(name)
        if v is None:                                   # missing measurement (e.g. silent video): use the training mean
            v = mu
        z += c * ((float(v) - mu) / (sd if sd else 1.0))
    return _sigmoid_pct(z)


def fuse_default(visual: float, audio: Optional[float], sync_corr: Optional[float]) -> Tuple[float, str]:
    """Returns (fake_pct, human-readable reason)."""
    if audio is None:
        return visual, "frames only (no usable audio track)"
    z = (W_VISUAL * _logit(visual) + W_AUDIO * _logit(audio)) / (W_VISUAL + W_AUDIO)
    fake = _sigmoid_pct(z)
    reason = f"weighted mean of frames {visual:.1f}% and audio {audio:.1f}% -> {fake:.1f}%"
    strong_v, strong_a = visual >= STRONG, audio >= STRONG
    if strong_v or (strong_a and visual > OTHER_NOT_REAL):
        # Frames confidently fake = face-swap/generated face; the soundtrack is often the ORIGINAL real voice, so a
        # real-sounding audio must not cancel it. Audio confidently fake needs the picture not to be clearly real.
        who = "frames and audio" if (strong_v and strong_a) else ("frames" if strong_v else "audio")
        if fake < FLOOR_FAKE_PCT:
            fake = FLOOR_FAKE_PCT
            reason += f"; raised to {FLOOR_FAKE_PCT:.0f}% because {who} alone is confidently fake"
    elif strong_a:
        fake = min(max(fake, 50.0), 53.0)
        reason += ("; audio is confidently fake but the frames look clearly real - possible voice dub, but also a "
                   "possible audio false alarm, so the call is held at UNCERTAIN")
    if sync_corr is not None and sync_corr < SYNC_BAD_BELOW:
        fake = min(100.0, fake + SYNC_NUDGE)
        reason += f"; mouth movement does not follow the audio (sync {sync_corr:.2f}), +{SYNC_NUDGE:.0f} points"
    return fake, reason
