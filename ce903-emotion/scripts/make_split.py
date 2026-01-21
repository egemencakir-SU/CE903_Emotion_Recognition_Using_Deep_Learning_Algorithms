import os
import json
from sklearn.model_selection import train_test_split

def collect_images(processed_root="data/processed_faces"):
    items = []
    for label in sorted(os.listdir(processed_root)):
        label_dir = os.path.join(processed_root, label)
        if not os.path.isdir(label_dir):
            continue
        # label_dir/<video_name>/frame_xxxxxx.jpg
        for video_name in os.listdir(label_dir):
            vdir = os.path.join(label_dir, video_name)
            if not os.path.isdir(vdir):
                continue
            for fname in os.listdir(vdir):
                if fname.lower().endswith(".jpg"):
                    items.append({"path": os.path.join(vdir, fname), "label": label, "video": video_name})
    return items

def main():
    items = collect_images()
    if not items:
        print("No processed images found. Run scripts/01_extract_faces.py first.")
        return

    # Baseline split: frame seviyesinde (daha doğru olan video-level split, sonra yaparsınız)
    train, val = train_test_split(items, test_size=0.2, random_state=42, stratify=[x["label"] for x in items])

    os.makedirs("data", exist_ok=True)
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(train, f, indent=2)
    with open("data/val.json", "w", encoding="utf-8") as f:
        json.dump(val, f, indent=2)

    print(f"Saved: data/train.json ({len(train)}), data/val.json ({len(val)})")

if __name__ == "__main__":
    main()
