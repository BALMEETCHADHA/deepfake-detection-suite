# Upload to GitHub, then deploy on Render

Run in this order: GitHub (remove old, push new) -> Render. Render builds from GitHub.

## Never upload
data/, final_test/, cache/, models_backup/, evaluation CSVs, 08_frontend/.env, tokens.
.gitignore excludes these. Do not use `git add -f` on them.

## Models
models/ is ignored. Without models/*.pt the live site cannot give REAL/FAKE results.
To deploy them, make the repository PRIVATE first (weights were trained on private files and
research datasets), then add only the three weight files:

    git add -f models/image_cnn.pt models/audio_cnn.pt models/signature_cnn.pt

## Render backend (Web Service, root directory blank)
- Build: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt && pip install facenet-pytorch --no-deps
- Start: cd 07_api_backend && python -m uvicorn main:app --host 0.0.0.0 --port $PORT
- Environment: PYTHON_VERSION=3.11.9 ; CORS_ALLOW_ORIGINS=<frontend URL, no trailing slash>
- Memory: not tested on Render. The 512 MB free instance may run out of memory.

## Render frontend (Static Site)
- Root directory: 08_frontend
- Build: npm ci && npm run build
- Publish directory: dist
- Environment: VITE_API_URL=<backend URL, no trailing slash> ; VITE_DEMO=0 ; NODE_VERSION=22
- After changing VITE_API_URL, redeploy the frontend.
