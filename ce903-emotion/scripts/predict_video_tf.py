import os
import argparse
from collections import Counter

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras


MODEL_PATH = os.path.join("models", "emotion_cnn.keras")

IMG_SIZE = (224, 224)

CLASS_NAMES = ["angry", "happy", "neutral", "sad"]
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv")

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


def str2bool(v):
    # Accepts: true/false, 1/0, yes/no
    if isinstance(v, bool):
        return v
    v = v.strip().lower()
    if v in ("true", "1", "yes", "y", "t"):
        return True
    if v in ("false", "0", "no", "n", "f"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected (true/false).")


def detect_largest_face(frame_bgr, min_size=64):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_size, min_size),
    )
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return frame_bgr[y:y+h, x:x+w]


def preprocess_face(face_bgr):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_rgb = cv2.resize(face_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    x = face_rgb.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=0)
    return x


def predict_video(model, video_path, stride=5, min_face=64):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    counts = Counter()
    total_used = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        face = detect_largest_face(frame, min_size=min_face)
        if face is None:
            frame_idx += 1
            continue

        x = preprocess_face(face)
        probs = model.predict(x, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_label = IDX_TO_CLASS[pred_idx]

        counts[pred_label] += 1
        total_used += 1
        frame_idx += 1

    cap.release()

    if total_used == 0:
        return total_used, counts, None, 0.0

    top_label, top_count = counts.most_common(1)[0]
    top_ratio = 100.0 * (top_count / total_used)
    return total_used, counts, top_label, top_ratio


def list_videos(folder_path):
    vids = []
    for name in sorted(os.listdir(folder_path)):
        p = os.path.join(folder_path, name)
        if os.path.isfile(p) and name.lower().endswith(VIDEO_EXTS):
            vids.append(p)
    return vids


parser = argparse.ArgumentParser()
parser.add_argument("--video", type=str, default=None, help="Path to a single input video file.")
parser.add_argument("--folder", type=str, default=None, help="Path to a folder containing multiple videos.")
parser.add_argument("--batch", type=str2bool, default=False, help="If true, process all videos in --folder.")
parser.add_argument("--stride", type=int, default=5, help="Use every Nth frame.")
args = parser.parse_args()


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Train first using scripts/train_cnn_tf.py")

model = keras.models.load_model(MODEL_PATH)

if not args.batch:
    if args.video is None:
        raise ValueError("Single video mode requires --video. Or use --batch true with --folder.")

    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video not found: {args.video}")

    total_frames, counts, top_label, top_ratio = predict_video(
        model=model,
        video_path=args.video,
        stride=args.stride
    )

    print("\n=== VIDEO EMOTION SUMMARY ===")
    print(f"video: {args.video}")
    print(f"total number of frames used: {total_frames}")
    for c in CLASS_NAMES:
        print(f"{c}: {counts.get(c, 0)}")

    if top_label is None:
        print("\nNo faces detected in the sampled frames.")
    else:
        print(f"\nfinal prediction: {top_label} ({top_ratio:.2f}%)")

if args.batch:
    if args.folder is None:
        raise ValueError("Batch mode requires --folder.")
    if not os.path.isdir(args.folder):
        raise FileNotFoundError(f"Folder not found: {args.folder}")

    videos = list_videos(args.folder)
    if len(videos) == 0:
        raise ValueError(f"No video files found in folder: {args.folder}")

    overall_video_labels = Counter()
    overall_frames_by_label = Counter()
    total_videos_processed = 0
    total_videos_no_face = 0

    print("\n=== BATCH VIDEO EMOTION SUMMARY ===")
    print(f"folder: {args.folder}")
    print(f"videos found: {len(videos)}")
    print(f"stride: {args.stride}\n")

    for vp in videos:
        total_frames, counts, top_label, top_ratio = predict_video(
            model=model,
            video_path=vp,
            stride=args.stride
        )

        print("--------------------------------------------------")
        print(f"video: {os.path.basename(vp)}")
        print(f"total number of frames used: {total_frames}")
        for c in CLASS_NAMES:
            print(f"{c}: {counts.get(c, 0)}")

        # Aggregate frame-level totals across the whole folder
        for c in CLASS_NAMES:
            overall_frames_by_label[c] += counts.get(c, 0)

        if top_label is None:
            total_videos_no_face += 1
            print("final prediction: N/A (no faces detected)")
        else:
            overall_video_labels[top_label] += 1
            print(f"final prediction: {top_label} ({top_ratio:.2f}%)")

        total_videos_processed += 1

    print("\n================ OVERALL SUMMARY ================")
    print(f"total videos processed: {total_videos_processed}")
    print(f"videos with no faces detected: {total_videos_no_face}")

    print("\nVideo-level majority results (count):")
    for c in CLASS_NAMES:
        print(f"{c}: {overall_video_labels.get(c, 0)}")

    decided = sum(overall_video_labels.values())
    if decided > 0:
        top_overall, top_count = overall_video_labels.most_common(1)[0]
        top_pct = 100.0 * top_count / decided
        print(f"\nOverall folder prediction: {top_overall} ({top_pct:.2f}% of videos)")
    else:
        print("\nOverall folder prediction: N/A (no videos had detectable faces)")

    print("\nFrame-level totals across all videos:")
    total_frames_all = sum(overall_frames_by_label.values())
    print(f"total frames used (all videos): {total_frames_all}")
    for c in CLASS_NAMES:
        print(f"{c}: {overall_frames_by_label.get(c, 0)}")
