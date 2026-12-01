# Prompt to paste into a coding assistant (attach this project)

This is my CNN deepfake detection project (read README.md first). MTCNN + EfficientNet-B0 for images,
ResNet-18 on log-mel spectrograms for audio, Siamese ResNet-18 for signatures; video reuses image and audio.

Rules:
- Do not change anything in 08_frontend, or the API routes and JSON fields it uses.
- Never decide real/fake from a file name, folder, metadata or the device that made the file.
- Never invent accuracy figures. Report only numbers produced by commands you actually ran.
- Training and prediction must use the same preprocessing (cnn/media.py, cnn/face.py). If it changes,
  increase PREPROC_VERSION and retrain.
- Never tune on test or final_test files.

Task: help me get it running and trained, one step at a time: images, then audio, then signatures, then video.
Run the tests and check_setup.py first. After each step, show me the output and fix errors before continuing.

Here is the command I ran and its full output:
<paste here>
