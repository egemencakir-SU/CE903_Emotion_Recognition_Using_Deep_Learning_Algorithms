import os
import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def get_face_cascade(cascade_path: str | None = None) -> cv2.CascadeClassifier:
    """
    Loads Haar Cascade for face detection.
    Priority:
      1) User-provided --cascade path
      2) OpenCV built-in path: cv2.data.haarcascades
    """
    if cascade_path:
        p = Path(cascade_path)
        if not p.exists():
            raise FileNotFoundError(f"Cascade file not found: {p}")
        cascade = cv2.CascadeClassifier(str(p))
    else:
        # This avoids broken/encoded paths like "Masaüstü" issues in site-packages
        default_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not default_path.exists():
            raise FileNotFoundError(
                "OpenCV haarcascade not found at expected location:\n"
                f"{default_path}\n"
                "Fix: reinstall opencv-python or provide --cascade path manually."
            )
        cascade = cv2.CascadeClassifier(str(default_path))

    if cascade.empty():
        raise RuntimeError(
            "Failed to load Haar Cascade (cascade is empty).\n"
            "Fix: use --cascade with a valid haarcascade_frontalface_default.xml path."
        )

    return cascade


def iter_video_files(src_root: Path):
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    for p in src_root.rglob("*"):
        if p.suffix.lower() in exts:
            yield p


def extract_faces_from_video(video_path: Path, out_dir: Path, face_cascade: cv2.CascadeClassifier, stride: int = 5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )

            if len(faces) > 0:
                # pick the largest face
                x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                face = frame[y:y + h, x:x + w]

                out_path = out_dir / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(out_path), face)
                saved += 1

        frame_idx += 1

    cap.release()
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=str, default="data/raw_videos",
                        help="Source folder containing class subfolders with videos (default: data/raw_videos)")
    parser.add_argument("--dst", type=str, default="data/processed_faces",
                        help="Destination folder to save extracted face frames (default: data/processed_faces)")
    parser.add_argument("--stride", type=int, default=5,
                        help="Save 1 frame every N frames (default: 5)")
    parser.add_argument("--cascade", type=str, default=None,
                        help="Optional path to haarcascade_frontalface_default.xml (overrides OpenCV default)")
    args = parser.parse_args()

    src_root = Path(args.src)
    dst_root = Path(args.dst)

    if not src_root.exists():
        raise FileNotFoundError(f"Source folder not found: {src_root}")

    face_cascade = get_face_cascade(args.cascade)

    videos = list(iter_video_files(src_root))
    print(f"Found videos: {len(videos)}")
    print(f"Src: {src_root}")
    print(f"Dst: {dst_root}")
    print(f"Stride: {args.stride}")

    for vpath in tqdm(videos, desc="Processing videos"):
        # expected: .../raw_videos/<label>/<video_name>.mp4
        try:
            label = vpath.parent.name
        except Exception:
            label = "unknown"

        # create a stable folder name per video
        video_stem = vpath.stem
        out_dir = dst_root / label / video_stem

        saved = extract_faces_from_video(vpath, out_dir, face_cascade, stride=args.stride)
        # if no face found, optionally keep folder empty; that's ok
        # print(f"{vpath} -> {saved} faces")

    print("Done.")


if __name__ == "__main__":
    main()
