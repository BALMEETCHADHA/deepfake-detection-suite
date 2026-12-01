"""Command-line demo for all five detectors (run from the project root).
    python -m demos.demo image photo.jpg
    python -m demos.demo audio voice.m4a [--reference known_real.wav]
    python -m demos.demo video clip.mp4 [--frames 12]
    python -m demos.demo signature questioned.jpg --reference genuine1.jpg [genuine2.jpg ...]
    python -m demos.demo document file.pdf
Add --json report.json to save the report.
"""
from __future__ import annotations
import argparse
from cnn import detectors


def run(args):
    refs = args.reference or []
    if args.kind == "image":
        return detectors.ImageDetector().predict(args.file)
    if args.kind == "document":
        return detectors.DocumentDetector().predict(args.file)
    if args.kind == "video":
        return detectors.VideoDetector(max_frames=max(1, min(60, args.frames))).predict(args.file)
    if args.kind == "audio":
        det = detectors.AudioDetector()
        result = det.predict(args.file)
        if refs:
            c = det.compare_speakers(refs[0], args.file)
            result.evidence.append(f"Speaker comparison: similarity {c['mfcc_cosine_similarity']} ({c['verdict']})")
        return result
    det = detectors.SignatureDetector()
    return det.compare(refs, args.file) if refs else det.single_image_check(args.file)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["image", "audio", "video", "signature", "document"])
    ap.add_argument("file")
    ap.add_argument("--reference", nargs="+")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    result = run(args)
    result.print_report()
    if args.json:
        result.save(args.json)
    return result


if __name__ == "__main__":
    main()
