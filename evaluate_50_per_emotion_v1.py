import os
import glob
import csv

import torch
from torch.utils.data import DataLoader

from train_ravdess_av import (
    Cfg,
    AVNet,
    RAVDESS_MP4_AV,
    collate,
    CLASS_NAMES,
    NUM_CLASSES,
    parse_ravdess,
)


# SETTINGS
 
ROOT = "/home/aniket/ravdess/RAVDESS_Project/RAVDESS"
CHECKPOINT = "/home/aniket/ravdess/RAVDESS_Project/best_model_song.pt"
RESULTS_DIR = "/home/aniket/ravdess/RAVDESS_Project/results"
TEST_ACTORS = {21, 22, 23, 24}

os.makedirs(RESULTS_DIR, exist_ok=True)


 
# Collect official test files only:
#   modality = 01  (audio-visual)
#   vocal    = 02  (song)
#   actor in {21,22,23,24}
 
def collect_official_test_paths(root):
    all_paths = glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True)  # FIXED
    if not all_paths:
        raise FileNotFoundError(f"No mp4 files found under {root}")

    selected = []
    for p in all_paths:
        try:
            meta = parse_ravdess(p)
        except Exception:
            continue

        if (
            meta["modality"] == 1 and
            meta["vocal"] == 2 and
            meta["actor"] in TEST_ACTORS
        ):
            selected.append(p)

    return sorted(selected)


 
# Evaluate
 
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_correct = 0
    total_samples = 0

    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES

    rows = []

    for batch in loader:
        audio_x = batch["audio_x"].to(device, non_blocking=True)
        audio_mask = batch["audio_mask"].to(device, non_blocking=True)
        video_x = batch["video_x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        actors = batch["actor"]

        logits, _ = model(audio_x, audio_mask, video_x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        for i in range(y.size(0)):
            true_cls = y[i].item()
            pred_cls = preds[i].item()
            conf = probs[i, pred_cls].item()
            actor = int(actors[i].item())

            total_samples += 1
            class_total[true_cls] += 1

            correct = int(pred_cls == true_cls)
            if correct:
                total_correct += 1
                class_correct[true_cls] += 1

            rows.append([
                actor,
                CLASS_NAMES[true_cls],
                CLASS_NAMES[pred_cls],
                f"{conf:.4f}",
                "Yes" if correct else "No"
            ])

    overall_acc = total_correct / max(total_samples, 1)

    return {
        "overall_acc": overall_acc,
        "total_correct": total_correct,
        "total_samples": total_samples,
        "class_correct": class_correct,
        "class_total": class_total,
        "rows": rows,
    }


 
# Save results
 
def save_results(results, counts):
    summary_path = os.path.join(RESULTS_DIR, "official_testset_summary.txt")
    detailed_csv = os.path.join(RESULTS_DIR, "official_testset_results.csv")
    per_emotion_csv = os.path.join(RESULTS_DIR, "official_testset_per_emotion.csv")

    with open(summary_path, "w") as f:
        f.write("OFFICIAL TEST-SET EVALUATION (Video_Song AV, Actors 21-24)\n")
        f.write("=" * 70 + "\n")
        f.write(
            f"Overall accuracy: {results['overall_acc']:.4f} "
            f"({results['total_correct']}/{results['total_samples']})\n\n"
        )

        f.write("Samples per emotion:\n")
        for emo_id in range(NUM_CLASSES):
            f.write(f"  {CLASS_NAMES[emo_id]:>8s}: {counts[emo_id]}\n")

        f.write("\nPer-emotion accuracy:\n")
        for emo_id in range(NUM_CLASSES):
            total = results["class_total"][emo_id]
            correct = results["class_correct"][emo_id]
            acc = correct / total if total > 0 else 0.0
            f.write(f"  {CLASS_NAMES[emo_id]:>8s}: {acc:.4f} ({correct}/{total})\n")

    with open(detailed_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Actor", "True Emotion", "Predicted Emotion", "Confidence", "Correct"])
        writer.writerows(results["rows"])

    with open(per_emotion_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Emotion", "Correct", "Total", "Accuracy"])
        for emo_id in range(NUM_CLASSES):
            total = results["class_total"][emo_id]
            correct = results["class_correct"][emo_id]
            acc = correct / total if total > 0 else 0.0
            writer.writerow([CLASS_NAMES[emo_id], correct, total, f"{acc:.4f}"])

    print("\nSaved files:")
    print(summary_path)
    print(detailed_csv)
    print(per_emotion_csv)


 
# Main
 
def main():
    print("Collecting official test files...")
    test_paths = collect_official_test_paths(ROOT)
    print(f"Found official test clips: {len(test_paths)}")

    if len(test_paths) == 0:
        raise RuntimeError("No official test clips found. Check ROOT path.")

    counts = [0] * NUM_CLASSES
    for p in test_paths:
        meta = parse_ravdess(p)
        counts[meta["y"]] += 1

    print("\nOfficial test-set counts per emotion:")
    for emo_id in range(NUM_CLASSES):
        print(f"  {CLASS_NAMES[emo_id]:>8s}: {counts[emo_id]}")

    cfg = Cfg(
        root=ROOT,
        subset="Video_Song_Actor_*",
    )

    dataset = RAVDESS_MP4_AV(cfg, test_paths, train=False)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\nDevice:", device)

    model = AVNet(
        n_mels=cfg.n_mels,
        d=cfg.d_model,
        num_classes=NUM_CLASSES,
        dropout=cfg.dropout,
        pretrained_video=True,
        hubert_model=cfg.hubert_model,
        hubert_freeze_layers=cfg.hubert_freeze_layers,
    ).to(device)

    print(f"Loading checkpoint: {CHECKPOINT}")
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))

    print("\nEvaluating...")
    results = evaluate(model, loader, device)

    print(
        f"\nOverall accuracy: {results['overall_acc']:.4f} "
        f"({results['total_correct']}/{results['total_samples']})"
    )

    print("\nPer-emotion accuracy:")
    for emo_id in range(NUM_CLASSES):
        total = results["class_total"][emo_id]
        correct = results["class_correct"][emo_id]
        acc = correct / total if total > 0 else 0.0
        print(f"  {CLASS_NAMES[emo_id]:>8s}: {acc:.4f} ({correct}/{total})")

    save_results(results, counts)


if __name__ == "__main__":  # FIXED
    main()
