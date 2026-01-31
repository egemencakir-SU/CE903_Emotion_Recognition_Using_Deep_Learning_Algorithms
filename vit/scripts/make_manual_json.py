import json
import os
import sys

# add project root to import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from make_split import collect_images


def main():
    items = collect_images(processed_root="data/manual_test/processed_faces")
    out_path = "data/manual_test/manual_test.json"

    os.makedirs("data/manual_test", exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)

    print("Saved:", out_path)
    print("Samples:", len(items))


if __name__ == "__main__":
    main()
