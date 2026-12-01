"""The five detectors used by the API. Same JSON report as before, so the frontend is unchanged."""
from __future__ import annotations
import os, time
import numpy as np

from common.schema import DetectionResult, verdict_from_scores
from cnn import media, models, scoring, face, fusion

MIN_AUDIO_SEC = 1.0


def _result(path, modality, fake, model, start, evidence, warnings, breakdown=None, subs=None, verdict=None):
    """fake=None means "could not be judged": shown as UNCERTAIN 50/50 with the reason."""
    judged = fake is not None
    fake = 50.0 if fake is None else float(np.clip(fake, 0, 100))
    verdict = verdict or (verdict_from_scores(fake, 100 - fake) if judged else "UNCERTAIN")
    meta = model.meta if model is not None else {}
    return DetectionResult(
        file=os.path.basename(path), modality=modality, verdict=verdict,
        confidence_fake_pct=round(fake, 2), confidence_real_pct=round(100 - fake, 2),
        model_used=f"{models.ARCH[model.kind]} CNN (trained on your data)" if model is not None else "no result from a trained CNN",
        model_reported_accuracy_pct=meta.get("test", {}).get("balanced_accuracy_pct"),
        evidence=evidence, warnings=warnings, scores_breakdown=breakdown or {}, sub_results=subs or [],
        processing_time_sec=round(time.time() - start, 3))


def _test_line(model):
    t = model.meta.get("test", {})
    return (f"Held-out test of this model (n={t.get('n')}): real files called fake {t.get('real_called_fake_pct')}%, "
            f"fake files called real {t.get('fake_called_real_pct')}%. Other kinds of files may score worse.")


class ImageDetector:
    def __init__(self):
        self.model, self.problem = models.load("image")

    def score_images(self, images):
        """-> [(fake_pct, face_found)]"""
        crops = [face.crop_face(im) for im in images]
        for crop, _ in crops:
            if max(crop.size) > 384:             # same shrink step as train_cnn.prepare_image
                crop.thumbnail((384, 384))
        z = self.model.logits([c for c, _ in crops])
        p = scoring.fake_pct(z, self.model.meta["threshold"], self.model.meta["temperature"])
        return [(float(v), f) for v, (_, f) in zip(p, crops)]

    def predict(self, path) -> DetectionResult:
        start = time.time()
        img = media.load_image(path)
        if self.model is None:
            return _result(path, "image", None, None, start, ["No verdict was produced."], [self.problem])
        p, found = self.score_images([img])[0]
        ev = [f"CNN score: {p:.1f}% fake.",
              "MTCNN found a face; the largest face was classified." if found else "MTCNN found no face; the whole image was classified.",
              _test_line(self.model)]
        return _result(path, "image", p, self.model, start, ev, [], {"face_found": found})


class AudioDetector:
    def __init__(self):
        self.model, self.problem = models.load("audio")

    def score_wave(self, y):
        """-> (fake_pct, per-window list, voiced seconds); fake_pct None if too little sound."""
        voiced = media.trim_silence(y)
        sec = len(voiced) / media.SR
        if sec < MIN_AUDIO_SEC:
            return None, [], sec
        z = self.model.logits([media.logmel(w) for w in media.audio_windows(voiced)])
        t, T = self.model.meta["threshold"], self.model.meta["temperature"]
        # median of window logits: one noisy window cannot flip a real recording
        return float(scoring.fake_pct(np.median(z), t, T)), scoring.fake_pct(z, t, T).tolist(), sec

    def predict(self, path) -> DetectionResult:
        start = time.time()
        if self.model is None:
            return _result(path, "audio", None, None, start, ["No verdict was produced."], [self.problem])
        p, windows, sec = self.score_wave(media.load_audio(path))
        if p is None:
            return _result(path, "audio", None, None, start, [f"Only {sec:.1f}s of sound."],
                           [f"At least {MIN_AUDIO_SEC:.0f}s of audible sound is needed."])
        ev = [f"CNN on log-mel spectrograms, {len(windows)} window(s), {sec:.1f}s of sound: {p:.1f}% fake.",
              f"Windows leaning fake: {sum(w > 50 for w in windows)} of {len(windows)}.", _test_line(self.model)]
        return _result(path, "audio", p, self.model, start, ev, [], {"windows": len(windows), "voiced_sec": round(sec, 2)})

    def compare_speakers(self, reference_path, questioned_path) -> dict:
        def embed(p):
            from scipy.fft import dct
            return dct(media.logmel(media.trim_silence(media.load_audio(p))), axis=0, norm="ortho")[1:20].mean(1)
        out = {"reference_file": os.path.basename(reference_path), "questioned_file": os.path.basename(questioned_path)}
        try:
            a, b = embed(reference_path), embed(questioned_path)
            sim = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
            out.update(mfcc_cosine_similarity=round(sim, 4), verdict="HEURISTIC ONLY - not speaker identification")
        except Exception as exc:
            out.update(mfcc_cosine_similarity=None, verdict=f"Could not compare ({type(exc).__name__})")
        return out


def visual_score(frame_pcts) -> float:
    """Mean of the more suspicious half of the frames: catches partial fakes without trusting a single frame."""
    s = sorted(frame_pcts, reverse=True)
    return float(np.mean(s[:max(1, (len(s) + 1) // 2)]))


class VideoDetector:
    def __init__(self, image=None, audio=None, max_frames: int = 12):
        self.image = image or ImageDetector()
        self.audio = audio or AudioDetector()
        self.max_frames = max_frames

    def predict(self, path, max_frames=None) -> DetectionResult:
        start = time.time()
        if self.image.model is None:
            return _result(path, "video", None, None, start, ["No verdict was produced."], [self.image.problem])
        frames = media.video_frames(path, max_frames or self.max_frames)
        if not frames:
            raise ValueError("Could not read any frame from this video.")
        scores = self.image.score_images([f for _, f in frames])
        with_face = [p for p, found in scores if found]
        used = with_face if len(with_face) >= 3 else [p for p, _ in scores]
        visual = visual_score(used)
        subs = [{"file": name, "verdict": verdict_from_scores(p, 100 - p), "confidence_fake_pct": round(p, 2),
                 "confidence_real_pct": round(100 - p, 2)} for (name, _), (p, _) in zip(frames, scores)]
        ev = [f"{len(frames)} frames sampled, MTCNN found a face in {len(with_face)}. Image CNN visual score: {visual:.1f}% fake."]
        warnings, audio_pct = [], None
        if self.audio.model is None:
            warnings.append("Soundtrack not checked. " + self.audio.problem)
        else:
            try:
                audio_pct = self.audio.score_wave(media.load_audio(path))[0]
                ev.append("No usable sound: judged on frames only." if audio_pct is None
                          else f"Audio CNN on the soundtrack: {audio_pct:.1f}% fake.")
            except Exception as exc:
                warnings.append(f"Soundtrack could not be read: {exc}")
        fake, why = fusion.fuse_default(visual, audio_pct, None)
        ev.append("Combined: " + why + ".")
        r = _result(path, "video", fake, self.image.model, start, ev, warnings,
                    {"visual_score": round(visual, 2), "audio_fake_pct": None if audio_pct is None else round(audio_pct, 2)}, subs)
        r.model_used = "MTCNN + EfficientNet-B0 CNN (frames)" + (" + ResNet-18 CNN (audio)" if audio_pct is not None else "")
        r.model_reported_accuracy_pct = None    # the image test accuracy is not a video accuracy
        return r


class SignatureDetector:
    def __init__(self):
        self.model, self.problem = models.load("signature")

    def compare(self, reference_path, questioned_path) -> DetectionResult:
        start = time.time()
        refs = [reference_path] if isinstance(reference_path, str) else list(reference_path)
        images = [media.signature_image(p) for p in refs + [questioned_path]]
        if self.model is None:
            return _result(questioned_path, "signature", None, None, start, ["No verdict was produced."], [self.problem])
        emb = self.model.embed(images)
        dist = float(np.mean(np.linalg.norm(emb[:-1] - emb[-1], axis=1)))
        p = float(scoring.fake_pct(dist, self.model.meta["threshold"], self.model.meta["temperature"]))
        v = {"FAKE": "FORGED", "REAL": "GENUINE", "UNCERTAIN": "UNCERTAIN"}[verdict_from_scores(p, 100 - p)]
        ev = [f"Siamese CNN distance to {len(refs)} reference(s): {dist:.3f} "
              f"(decision line {self.model.meta['threshold']:.3f}; smaller = more alike).", _test_line(self.model)]
        return _result(questioned_path, "signature", p, self.model, start, ev, [], {"distance": round(dist, 4)}, verdict=v)

    def single_image_check(self, questioned_path) -> DetectionResult:
        start = time.time()
        media.signature_image(questioned_path)
        return _result(questioned_path, "signature", None, None, start,
                       ["Not judged: no genuine reference signature was given."],
                       ["Add a known-genuine signature of the same person in the reference box. Whether a signature "
                        "is forged cannot be decided without knowing what the genuine one looks like."])


class DocumentDetector:
    def __init__(self, image=None):
        self.image = image or ImageDetector()

    def predict(self, path) -> DetectionResult:
        from cnn.document_scanner import extract
        from cnn.metadata_forensics import build_pdf_metadata_evidence, build_office_metadata_evidence
        start = time.time()
        images, meta = extract(path)
        build = build_pdf_metadata_evidence if path.lower().endswith(".pdf") else build_office_metadata_evidence
        ev = list(build(meta)[0])          # metadata is shown as information; it does not change the score
        if self.image.model is None or not images:
            why = self.image.problem if self.image.model is None else "No images found in this document."
            return _result(path, "document", None, None, start, ev, [why])
        scores = self.image.score_images([media.load_image(im) for _, im in images])
        subs = [{"file": name, "verdict": verdict_from_scores(p, 100 - p), "confidence_fake_pct": round(p, 2),
                 "confidence_real_pct": round(100 - p, 2)} for (name, _), (p, _) in zip(images, scores)]
        worst = max(p for p, _ in scores)
        ev.insert(0, f"{len(images)} image(s) checked by the image CNN; highest score {worst:.1f}% fake.")
        return _result(path, "document", worst, self.image.model, start, ev,
                       ["Only the images are judged, not edits to the text."], subs=subs)
