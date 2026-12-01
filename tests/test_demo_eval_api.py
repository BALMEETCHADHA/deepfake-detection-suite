"""Tests for the demo, signature evaluation and API. API tests are skipped if fastapi/httpx are not installed."""
import os, sys, tempfile, unittest
from unittest import mock
from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "07_api_backend")]
from cnn import models
from demos import demo
from train import evaluate

try:
    from fastapi.testclient import TestClient
    import main as api
except Exception:
    api = None


def make_sig(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.new("L", (400, 200), 235)
    ImageDraw.Draw(im).line([(40, 100), (140, 40), (240, 160), (360, 80)], fill=20, width=5)
    im.save(path)
    return path


class DemoAndEval(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.sig = make_sig(os.path.join(self.d, "s.png"))

    def test_demo_untrained_and_json(self):
        out = os.path.join(self.d, "r.json")
        with mock.patch.object(models, "MODEL_DIR", self.d):
            for argv in (["image", self.sig], ["signature", self.sig, "--reference", self.sig], ["signature", self.sig]):
                self.assertEqual(demo.main(argv + ["--json", out]).verdict, "UNCERTAIN")
        self.assertTrue(os.path.isfile(out))

    def test_signature_cases(self):
        for sub in ("reference", "genuine", "forged"):
            make_sig(os.path.join(self.d, "t", "anu", sub, "a.png"))
        cases = evaluate.signature_cases(os.path.join(self.d, "t"))
        self.assertEqual([c["truth"] for c in cases], ["GENUINE", "FORGED"])


@unittest.skipIf(api is None, "fastapi/httpx not installed")
class Api(unittest.TestCase):
    def test_health_and_signature(self):
        d = tempfile.mkdtemp()
        sig = make_sig(os.path.join(d, "s.png"))
        with mock.patch.object(models, "MODEL_DIR", d):
            api._detectors.clear()
            c = TestClient(api.app)
            self.assertEqual(c.get("/api/health").json()["status"], "ok")
            with open(sig, "rb") as a, open(sig, "rb") as b:
                r = c.post("/api/signature", files={"questioned": ("s.png", a), "reference": ("s.png", b)})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["verdict"], "UNCERTAIN")
            self.assertIn("confidence_level", r.json())
        api._detectors.clear()


if __name__ == "__main__":
    unittest.main()
