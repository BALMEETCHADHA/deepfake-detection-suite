# Multi-Modal Deepfake Detection Suite using CNNs and MTCNN (v8)

The frontend (`08_frontend`) is unchanged. The backend is new.

| Input | Pipeline |
|---|---|
| Image | EXIF rotation -> MTCNN face crop (whole image if no face) -> EfficientNet-B0 CNN |
| Audio | ffmpeg decode, 16 kHz -> silence trim -> 4 s log-mel spectrograms -> ResNet-18 CNN -> median of windows |
| Video | sampled frames -> MTCNN -> image CNN; soundtrack -> audio CNN; rule-based score fusion |
| Signature | ink cleanup -> Siamese ResNet-18 CNN -> distance to genuine reference(s) |
| Document | embedded images -> MTCNN + image CNN (metadata is shown, not scored) |

MTCNN is itself a cascade of three small CNNs. Score fusion is a fixed rule, not a CNN.

## Quick start (Windows)
Install first: **Python 3.11** (tick "Add python.exe to PATH"), **Node.js LTS (22 or newer)** and **Git**.
1. Double-click `setup.bat`. It installs everything, runs the tests and `smoke_test.py`, and creates the data folders.
   It needs internet and can take a long time.
2. Double-click `start_backend.bat`, then `start_frontend.bat`. Keep both windows open.
3. Open the address shown by the frontend window (usually `http://localhost:5173`).

Until you train (sections 2 and 3), every result is UNCERTAIN. For commands below, first run `.\.venv\Scripts\Activate.ps1`
(if PowerShell blocks it: `Set-ExecutionPolicy -Scope Process RemoteSigned`).

## Upload to GitHub
Create an **empty** repository on github.com (no README, .gitignore or license). In this folder:
```powershell
git init
git add .
git status          # must NOT list data/, final_test/, models/, .venv/, node_modules/ or .env
git commit -m "CNN + MTCNN deepfake detection suite"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```
Use git or GitHub Desktop, not drag-and-drop on the website, which can miss `.github/` and upload folders you should not.
Then open the repository's **Actions** tab. The `check` run tests the backend (including real training on tiny random
files) and builds the frontend. Green means the code runs there; it is **not** an accuracy result. More in `GIT_SETUP.md`.

## Folder map
```
07_api_backend/   FastAPI server          08_frontend/   React web page
cnn/              CNN models, MTCNN, detectors
train/            training and evaluation  demos/        command line
tests/            unit tests               colab/        GPU notebooks
common/           shared report format     smoke_test.py full-system check
```

## Read this first
* **No trained models are included.** Until you train, every result is UNCERTAIN and says why.
* Unit tests use stand-ins for the CNNs. `smoke_test.py` runs the real libraries; it had **not been run** when this
  project was written (PyTorch was unavailable there). Run it, or check the GitHub Actions result, before relying on the code.
* No detector is always right. A new fake generator, heavy forwarding/compression or a screen recording can fool it.
* There is no rule such as "files from my phone are real". The CNN judges content, so it must **learn** your phone files.

## 1. Install manually (if you do not use setup.bat; also reuse these on Mac/Linux)
```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install facenet-pytorch --no-deps
python -m unittest discover tests
python smoke_test.py
python make_folders.py
python check_setup.py
```
With an NVIDIA GPU, install the CUDA build of torch and torchvision (see pytorch.org); otherwise training runs on CPU.

## 2. Put your data in these folders
The folder directly under `real` / `fake` is the **source**. Results are reported per source.
```
data/image/real/phone/      your camera photos
data/image/real/ffpp/       real faces / frames from your dataset
data/image/fake/ffpp/       manipulated frames
data/image/fake/gemini/     Gemini-generated images
data/video/real/phone/      data/video/real/ffpp/
data/video/fake/ffpp/       data/video/fake/gemini/
data/audio/real/phone/      your phone recordings
data/audio/fake/gemini/     data/audio/fake/other_tts/
data/signature/genuine/     CEDAR full_org
data/signature/forged/      CEDAR full_forg
```
* The image CNN trains on `data/image` **and** frames from `data/video`.
* Keep original FaceForensics++ names (`048.mp4`, `048_029.mp4`): they keep the same person out of both training and test.
* Pieces of one recording must be named `name__part1`, `name__part2`, so they stay in one split. For other
  near-duplicates (burst photos, several clips of one session), give them the same `name__1`, `name__2` pattern.
* FaceForensics++ mainly covers manipulated faces. It does not teach the model what **Gemini** output looks like, so add Gemini samples.
* Both classes need variety: faces and non-faces, indoor and outdoor, several phones if possible. If every real file is a
  large phone photo and every fake a small square, the CNN may learn that difference instead.
* Audio: FaceForensics++ is not an audio dataset. Add fake speech from Gemini and other voice generators (public sets:
  ASVspoof, Fake-or-Real), and real speech and sounds from several settings. If real includes game or music audio recorded
  by phone, include similar fake audio too.
* iPhone HEIC photos are not supported: export as JPG.

### How much data
These are starting targets, not guarantees. The script's hard minimum (20 train, 4 validation, 4 test per class) only proves it runs.

| | per class | of which |
|---|---|---|
| Images | 2000+ | 300+ your phone photos (real), 300+ Gemini (fake) |
| Videos | 100+ | 30+ phone (real), 30+ Gemini (fake) |
| Audio | 300+ separate clips | 100+ phone (real), 100+ Gemini (fake) |
| Signatures | CEDAR (55 signers) | |

**Before training**, move about 10% of your phone and Gemini files to `final_test/<image|audio|video>/<real|fake>/<source>/`.
Never train on them.

## 3. Quick check, then train: images, audio, signatures
Quick check (shows that the code runs; the numbers mean nothing):
```powershell
python -m train.train_cnn image --epochs 2
```
Full training, in this order:
```powershell
python -m train.train_cnn image
python -m train.train_cnn audio
python -m train.train_signature
python check_setup.py
```
The first run downloads ImageNet starting weights (internet needed). Use a GPU; on CPU, image training is very slow.
Colab: open `colab/3_train_cnn.ipynb`. Output: `models/*_cnn.pt` and `*_report.json`. Back them up (git ignores `models/`).
Video has no separate training: it uses the image and audio CNNs.

## 4. Measure on your final test files
```powershell
python -m train.evaluate image final_test/image --csv image_eval.csv
python -m train.evaluate audio final_test/audio --csv audio_eval.csv
python -m train.evaluate video final_test/video --csv video_eval.csv
```
Report these numbers, per source, including UNCERTAIN. If you change the training data because of these results,
collect new final test files before quoting a final number.

| What you see | What to do |
|---|---|
| Phone files called fake | Add more varied phone files to `real/phone`, retrain |
| Gemini files called real | Add more varied Gemini files to `fake/gemini`, retrain |
| Test report excellent, final test poor | The model learned your dataset, not fakes in general. Add more sources |
| Video poor but images good | Add more videos to `data/video`, retrain the image CNN |
| Real video called fake because of sound | Add that kind of real audio to the audio data, retrain audio |

## 5. Run the app
Terminal 1:
```powershell
.\.venv\Scripts\Activate.ps1
cd 07_api_backend
python -m uvicorn main:app --port 8000
```
Terminal 2:
```powershell
cd 08_frontend
Copy-Item env.example .env
npm install
npm run dev
```
Keep `VITE_DEMO=0`. Demo mode invents results from the file name. Restart the API after training.
`http://localhost:8000/api/health` shows which models are trained.

**Signatures:** always upload a known-genuine reference of the same person, photographed in dark ink on plain paper.
Without one the answer is UNCERTAIN by design. CEDAR is scanned data, so test your phone photos before trusting results.
The "speaker comparison" for audio is a simple heuristic, not a CNN and not speaker identification.

## 6. Demos, tests, notebooks
```powershell
python -m demos.demo image photo.jpg
python -m demos.demo audio voice.m4a
python -m demos.demo video clip.mp4
python -m demos.demo signature questioned.jpg --reference genuine.jpg
python -m demos.demo document file.pdf
pip install -r requirements-dev.txt
python -m unittest discover tests
```
Signature test layout: `final_test/signature/<person>/reference/`, `genuine/`, `forged/`
(use people whose signatures were not in training), then `python -m train.evaluate signature final_test/signature`.
Documents: `python -m train.evaluate document final_test/document` with `real/` and `fake/` folders.

Colab: `colab/3_train_cnn.ipynb` first, then `1_run_demo_and_backend.ipynb` and `2_evaluate_accuracy.ipynb`.
Pushing to GitHub: `GIT_SETUP.md`.

## For your project report
Transfer learning from ImageNet; binary cross-entropy (image, audio) and triplet loss (signature); augmentation applied
to both classes (JPEG, resizing, blur, noise, band-limit, SpecAugment); class and source balanced sampling; grouped
train/validation/test split; threshold and temperature chosen on validation only; test metrics: accuracy, balanced
accuracy, ROC-AUC, false-alarm and miss rates, per-source accuracy. Signature testing uses signers unseen in training.
Quote only results from this version's reports. Figures from an earlier model, such as 99.1%, **do not apply**.
