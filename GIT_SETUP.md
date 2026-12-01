# Git Setup, Push & Sharing Guide

Follow these in order. Total time: ~10 minutes the first time.

## 1. Create the GitHub repo (do this on github.com first)
1. Go to https://github.com/new
2. **Repository name**: `deepfake-detection-suite` (or whatever you like — keep it lowercase, no spaces)
3. **Description** (copy-paste this):
   > Multi-modal deepfake/forgery detection backend — image, document, audio, video, and signature
   > verification, using CNN and MTCNN models. Built for
   > IILM University capstone project (BT-155).
4. **Visibility**: Public (so teammates and Colab can access it without auth headaches) — or Private
   if you'd rather add teammates individually as collaborators.
5. **Do NOT** check "Add a README" / "Add .gitignore" / "Add license" — you already have all of these
   locally, checking them creates conflicts on your first push.
6. Click **Create repository**. GitHub will show you a page with commands — ignore it, use the ones below.

## 2. Push your local project (run these in a terminal, inside the `deepfake_cnn_suite` folder)

```bash
cd path/to/deepfake_cnn_suite

git init
git add .
git commit -m "Initial commit: CNN + MTCNN deepfake detection suite"
git branch -M main

# Replace YOUR_USERNAME and YOUR_REPO with your actual GitHub username and repo name:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

If it asks for credentials: GitHub no longer accepts your account password for git operations.
Use a **Personal Access Token** instead:
- github.com → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token
- Scope: `repo` → Generate → copy the token
- When `git push` asks for a password, paste the token instead (not your GitHub login password)

Or, simpler: install **GitHub Desktop** (desktop.github.com), sign in there, then "Add local repository"
and click Publish — no token juggling needed.

## 3. Notes for this version
The Colab notebooks in `colab/` load the project zip from Google Drive, so no links need editing.
**Never commit** your ngrok token, `08_frontend/.env`, `data/`, `final_test/` or `models/`.

## 4. Adding your teammates
- Go to your repo on GitHub → Settings → Collaborators → Add people → enter their GitHub usernames or emails.
- They then clone it themselves:
  ```bash
  git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
  ```

## 5. Sharing the link
Once pushed, share **the repo URL** directly:
```
https://github.com/YOUR_USERNAME/YOUR_REPO
```
That link gives access to the code (for a private repo, only to people you add).

## 6. Keeping it updated after this (normal workflow going forward)
Whenever you or a teammate changes code:
```bash
git add .
git commit -m "Describe what you changed"
git push
```
Whenever you want the latest version someone else pushed:
```bash
git pull
```

## Quick troubleshooting
| Problem | Fix |
|---|---|
| `fatal: not a git repository` | You're not inside the `deepfake_cnn_suite` folder — `cd` into it first |
| `remote origin already exists` | You already ran `git remote add origin` once — skip that line, just `git push` |
| Push asks for password and fails | Use a Personal Access Token (step 2) instead of your GitHub password |
| Colab clone fails with 404 | Double-check the repo name/visibility — if it's Private, Colab's `git clone` needs a token too, or make the repo Public |
| Large files rejected on push | Make sure `.gitignore` is actually committed (`git status` shouldn't show `data/`, `models/` or `*.pt` files as untracked-but-huge) |
