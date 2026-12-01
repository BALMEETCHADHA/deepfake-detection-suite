"""python -m unittest discover tests   (CNNs are replaced by stubs: this tests the code around them, not accuracy)"""
import os, sys, tempfile, unittest, wave
from unittest import mock
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cnn import media, scoring, models, detectors, face, fusion
from train import data as D, evaluate, train_signature as ts


class Stub:
    def __init__(self, kind, logit=0.0, emb=None):
        self.kind, self.z, self.emb = kind, logit, emb
        self.meta = {"threshold": 0.0, "temperature": 1.0, "test": {}}
    def logits(self, items): return np.full(len(items), self.z)
    def embed(self, images): return self.emb


def with_stub(cls, stub):
    with mock.patch.object(models, "load", return_value=(stub, "")):
        return cls()


class Tests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.wav = os.path.join(self.dir, "a.wav")
        y = 0.3 * np.sin(2 * np.pi * 220 * np.arange(16000 * 7) / 16000)
        with wave.open(self.wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((y * 32767).astype("<i2").tobytes())
        self.img = os.path.join(self.dir, "i.png")
        Image.new("RGB", (320, 240), (90, 90, 90)).save(self.img)
        self.sig = os.path.join(self.dir, "s.png")
        s = Image.new("L", (500, 300), 235); ImageDraw.Draw(s).line([(80, 150), (200, 90), (280, 210), (420, 140)], fill=20, width=5); s.save(self.sig)

    def test_audio_pipeline(self):
        y = media.load_audio(self.wav)
        self.assertEqual(len(y), 112000)
        self.assertEqual(media.logmel(media.audio_windows(y)[0]).shape, (64, 401))
        self.assertEqual(len(media.audio_windows(y[:20000])[0]), 64000)
        self.assertEqual(len(media.trim_silence(np.zeros(16000, np.float32))), 0)

    def test_signature_cleanup(self):
        out = np.array(media.signature_image(self.sig))
        self.assertEqual(out.shape, (224, 224, 3)); self.assertGreater(out[0, 0, 0], 240); self.assertLess(out.min(), 80)
        blank = os.path.join(self.dir, "b.png"); Image.new("L", (300, 200), 240).save(blank)
        with self.assertRaises(ValueError): media.signature_image(blank)

    def test_threshold_and_metrics(self):
        y = [0] * 50 + [1] * 50; z = list(np.linspace(-6, -2, 50)) + list(np.linspace(-1, 3, 50))
        t, T = scoring.fit_threshold_temperature(z, y)
        self.assertTrue(-2 <= t <= -1); self.assertEqual(scoring.report(y, z, t)["accuracy_pct"], 100)
        self.assertAlmostEqual(float(scoring.fake_pct(t, t, T)), 50)

    def test_split_has_no_leakage(self):
        items = [{"path": f"/v/{i:03d}.mp4", "label": 0, "source": "real/ffpp"} for i in range(60)]
        items += [{"path": f"/f/{i:03d}_{i + 1:03d}.mp4", "label": 1, "source": "fake/ffpp"} for i in range(0, 60, 2)]
        items += [{"path": f"/p/IMG_20250101_{i}.jpg", "label": 0, "source": "real/phone"} for i in range(30)]
        D.split(items)
        where = {}
        for it in items:
            for k in D.identity_keys(it["path"]):
                where.setdefault(k, set()).add(it["split"])
        self.assertTrue(all(len(v) == 1 for v in where.values()))
        self.assertEqual({i["split"] for i in items if i["source"] == "real/phone"}, {"train", "val", "test"})
        w = D.sample_weights(items)
        self.assertAlmostEqual(sum(x for x, i in zip(w, items) if i["label"] == 0), sum(x for x, i in zip(w, items) if i["label"] == 1))

    def test_copies_stay_in_one_split_and_cross_class_copy_stops(self):
        items = []
        for i in range(30):
            for tag in ("a", "b"):                      # two identical copies under different names
                p = os.path.join(self.dir, f"{tag}{i}.bin")
                open(p, "wb").write(f"content-{i}".encode())
                items.append({"path": p, "label": 0, "source": "real/x"})
        D.split(items)
        for i in range(30):
            self.assertEqual(items[2 * i]["split"], items[2 * i + 1]["split"])
        with self.assertRaises(SystemExit):
            D.split(items + [{**items[0], "label": 1, "source": "fake/x"}])

    def test_untrained_gives_clear_uncertain_everywhere(self):
        with mock.patch.object(models, "MODEL_DIR", self.dir):
            for r in (detectors.ImageDetector().predict(self.img), detectors.AudioDetector().predict(self.wav),
                      detectors.SignatureDetector().compare(self.sig, self.sig)):
                self.assertEqual(r.verdict, "UNCERTAIN"); self.assertIn("not trained", r.warnings[0])

    def test_trained_paths_both_directions(self):
        with mock.patch.object(face, "crop_face", lambda im: (im, False)):
            for z, v in ((-4, "REAL"), (4, "FAKE")):
                self.assertEqual(with_stub(detectors.ImageDetector, Stub("image", z)).predict(self.img).verdict, v)
                self.assertEqual(with_stub(detectors.AudioDetector, Stub("audio", z)).predict(self.wav).verdict, v)

    def test_video(self):
        import cv2
        p = os.path.join(self.dir, "v.mp4")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
        for _ in range(30): vw.write(np.zeros((120, 160, 3), np.uint8))
        vw.release()
        self.assertEqual(len(media.video_frames(p, 8)), 8)
        self.assertEqual(len(media.load_audio(p)) if _has_audio(p) else 0, 0)
        with mock.patch.object(face, "crop_face", lambda im: (im, True)):
            d = detectors.VideoDetector(with_stub(detectors.ImageDetector, Stub("image", -4)), with_stub(detectors.AudioDetector, Stub("audio", -4)))
            r = d.predict(p)
        self.assertEqual(r.verdict, "REAL"); self.assertEqual(len(r.sub_results), 12)

    def test_fusion_rules(self):
        self.assertGreater(fusion.fuse_default(95, 5, None)[0], 53)       # face swap with real voice
        self.assertLess(fusion.fuse_default(5, 5, None)[0], 47)
        self.assertTrue(47 <= fusion.fuse_default(5, 99.9, None)[0] <= 53)

    def test_signature_verdicts(self):
        near = np.array([[1.0, 0], [1.0, 0]]); far = np.array([[1.0, 0], [-1.0, 0]])
        for emb, v in ((near, "GENUINE"), (far, "FORGED")):
            d = with_stub(detectors.SignatureDetector, Stub("signature", emb=emb)); d.model.meta.update(threshold=0.8, temperature=0.1)
            self.assertEqual(d.compare(self.sig, self.sig).verdict, v)
        self.assertEqual(d.single_image_check(self.sig).verdict, "UNCERTAIN")

    def test_signature_data_helpers(self):
        self.assertEqual(ts.signer_of("/d/genuine/original_12_3.png", "/d"), "12")
        self.assertEqual(ts.signer_of("/d/forged/anu/x.png", "/d"), "anu")
        parts = ts.split_signers([str(i) for i in range(55)], 1)
        self.assertFalse(set(parts["train"]) & set(parts["test"]))
        pairs = ts.eval_pairs({"1": {"genuine": list("abcd"), "forged": list("xy")}}, ["1"], 0)
        self.assertEqual(sum(p[2] for p in pairs), len(pairs) / 2)

    def test_evaluate_summary(self):
        s = evaluate.summarise([{"source": "real/phone", "truth": "REAL", "verdict": "FAKE"}])
        self.assertEqual(s["real/phone"]["wrong"], 1)


def _has_audio(p):
    try: return len(media.load_audio(p)) > 0
    except ValueError: return False


if __name__ == "__main__":
    unittest.main()
