import os
import json
import random
from collections import defaultdict

def collect_images(processed_root="data/processed_faces"):
    items = []
    for label in sorted(os.listdir(processed_root)):
        label_dir = os.path.join(processed_root, label)
        if not os.path.isdir(label_dir):
            continue

        # label_dir/<video_folder>/frame_xxxxxx.jpg
        for video_folder in os.listdir(label_dir):
            vdir = os.path.join(label_dir, video_folder)
            if not os.path.isdir(vdir):
                continue

            for fname in os.listdir(vdir):
                if not fname.lower().endswith(".jpg"):
                    continue

                fpath = os.path.join(vdir, fname)
                if not os.path.exists(fpath):
                    continue

                items.append({"path": fpath, "label": label, "video": video_folder})

    return items


items = collect_images()
if not items:
    raise RuntimeError("No processed images found. Run scripts/extract_faces.py first.")

# Group by video so that frames from the same video never leak across splits
by_video = defaultdict(list)
for it in items:
    by_video[it["video"]].append(it)

videos = list(by_video.keys())
random.seed(42)
random.shuffle(videos)

n = len(videos)
n_train = int(0.70 * n)
n_val = int(0.20 * n)
# Remaining goes to test
train_videos = set(videos[:n_train])
val_videos = set(videos[n_train:n_train + n_val])
test_videos = set(videos[n_train + n_val:])

train_items = [it for v in train_videos for it in by_video[v]]
val_items   = [it for v in val_videos   for it in by_video[v]]
test_items  = [it for v in test_videos  for it in by_video[v]]

os.makedirs("data", exist_ok=True)
with open("data/train.json", "w", encoding="utf-8") as f:
    json.dump(train_items, f, indent=2)
with open("data/val.json", "w", encoding="utf-8") as f:
    json.dump(val_items, f, indent=2)
with open("data/test.json", "w", encoding="utf-8") as f:
    json.dump(test_items, f, indent=2)

print("=== VIDEO-LEVEL SPLIT SUMMARY ===")
print(f"videos total: {n}")
print(f"videos train: {len(train_videos)} | val: {len(val_videos)} | test: {len(test_videos)}")
print(f"frames train: {len(train_items)} | val: {len(val_items)} | test: {len(test_items)}")
print("Saved: data/train.json, data/val.json, data/test.json")

def main():
    items = collect_images()
    if not items:
        raise RuntimeError("No processed images found. Run scripts/extract_faces.py first.")

    # (buradaki mevcut split kodun aynen burada kalsın)

if __name__ == "__main__":
    main()
