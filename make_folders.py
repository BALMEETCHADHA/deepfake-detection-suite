"""python make_folders.py -> creates the empty data folders."""
import os
for p in ["data/image/real/phone", "data/image/real/ffpp", "data/image/fake/ffpp", "data/image/fake/gemini",
          "data/video/real/phone", "data/video/real/ffpp", "data/video/fake/ffpp", "data/video/fake/gemini",
          "data/audio/real/phone", "data/audio/fake/gemini", "data/audio/fake/other_tts",
          "data/signature/genuine", "data/signature/forged",
          "final_test/image/real/phone", "final_test/image/fake/gemini",
          "final_test/video/real/phone", "final_test/video/fake/gemini",
          "final_test/audio/real/phone", "final_test/audio/fake/gemini"]:
    os.makedirs(p, exist_ok=True)
print("Folders created under data/ and final_test/. Put your files in them (see README.md).")
