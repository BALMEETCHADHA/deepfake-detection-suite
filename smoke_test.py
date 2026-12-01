"""Full-system check with the REAL libraries (torch, MTCNN, FastAPI):  python smoke_test.py
Makes tiny random files, trains every CNN for one epoch, loads the models and calls every API route.
It proves the code RUNS. It says NOTHING about accuracy. Everything is made in a temporary folder and deleted,
so these throwaway models can never be used by your app.
"""
import os, random, shutil, subprocess, sys, tempfile, wave

ROOT = os.path.dirname(os.path.abspath(__file__))


def make_data(base):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(0)
    for label, cls in enumerate(("real", "fake")):
        os.makedirs(f"{base}/image/{cls}/synthetic")
        os.makedirs(f"{base}/audio/{cls}/synthetic")
        for i in range(40):
            a = np.clip(rng.normal(80 + 90 * label, 30, (160, 160, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(a).save(f"{base}/image/{cls}/synthetic/sample_{cls}{i}.png")
            y = 0.3 * np.sin(2 * np.pi * (200 + 600 * label + i) * np.arange(32000) / 16000) + rng.normal(0, 0.01, 32000)
            with wave.open(f"{base}/audio/{cls}/synthetic/sample_{cls}{i}.wav", "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
                w.writeframes((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
    r = random.Random(0)
    for signer in range(1, 13):
        points = [(40 + i * 60, r.randint(40, 200)) for i in range(7)]
        for kind, count, noise in (("genuine", 3, 5), ("forged", 2, 45)):
            os.makedirs(f"{base}/signature/{kind}", exist_ok=True)
            for n in range(count):
                im = Image.new("L", (460, 240), 240)
                ImageDraw.Draw(im).line([(x, y + r.randint(-noise, noise)) for x, y in points], fill=15, width=5)
                im.save(f"{base}/signature/{kind}/{kind}_{signer}_{n + 1}.png")
    video = f"{base}/clip.mp4"
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(20):
        vw.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    vw.release()
    return video


def run(args, env):
    print("\n>>>", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=env, check=True)


def check_api(base, video):
    sys.path[:0] = [ROOT, os.path.join(ROOT, "07_api_backend")]
    import pymupdf
    from fastapi.testclient import TestClient
    import main
    client = TestClient(main.app)
    health = client.get("/api/health").json()
    assert all(health["trained_models"].values()), health
    image = f"{base}/image/real/synthetic/sample_real0.png"
    audio = f"{base}/audio/real/synthetic/sample_real0.wav"
    sig = f"{base}/signature/genuine/genuine_1_1.png"
    pdf = f"{base}/doc.pdf"
    doc = pymupdf.open()
    doc.new_page().insert_image(pymupdf.Rect(20, 20, 220, 220), filename=image)
    doc.save(pdf)
    calls = {"image": {"file": image}, "audio": {"file": audio, "reference": audio}, "video": {"file": video},
             "signature": {"questioned": sig, "reference": sig}, "document": {"file": pdf}}
    for route, files in calls.items():
        handles = {k: (os.path.basename(v), open(v, "rb")) for k, v in files.items()}
        response = client.post(f"/api/{route}", files=handles)
        for _, h in handles.values():
            h.close()
        assert response.status_code == 200, f"/api/{route}: {response.text}"
        body = response.json()
        assert "CNN" in body["model_used"] and "confidence_level" in body, body
        print(f"  /api/{route}: ok")


def main():
    if "--check-api" in sys.argv:
        check_api(sys.argv[-2], sys.argv[-1])
        return
    tmp = tempfile.mkdtemp(prefix="smoke_")
    try:
        video = make_data(f"{tmp}/data")
        env = dict(os.environ, CNN_MODEL_DIR=f"{tmp}/models")
        quick = ["--epochs", "1", "--no-pretrained"]
        for kind in ("image", "audio"):
            run(["train.train_cnn", kind, "--data", f"{tmp}/data", "--cache", f"{tmp}/cache_{kind}", "--batch", "8", *quick], env)
        run(["train.train_signature", "--data", f"{tmp}/data/signature", "--steps", "2", *quick], env)
        run(["smoke_test", "--check-api", f"{tmp}/data", video], env)     # new process, so it sees the temporary models
        print("\nSMOKE TEST PASSED: training, model loading and all API routes run. (This is not an accuracy result.)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
