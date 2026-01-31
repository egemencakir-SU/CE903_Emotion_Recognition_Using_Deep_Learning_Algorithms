# ViT Emotion Recognition (RAVDESS)

Vision Transformer (ViT) baseline for facial emotion recognition using RAVDESS video-only samples.
Classes: angry, happy, neutral, sad.

## Setup
Create and activate a Python 3.11 virtual environment, then install dependencies:

pip install -r requirements.txt

### PyTorch (RTX 5080 / sm_120)
Install a CUDA-enabled nightly build (example):
python -m pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

## Pipeline
1) Prepare videos:
python scripts/prepare_ravdess.py --video_only

2) Extract faces:
python scripts/extract_faces.py --src data/raw_videos --dst data/processed_faces --stride 5 --cascade scripts/assets/haarcascade_frontalface_default.xml

3) Split:
python scripts/make_split.py

4) Train:
python scripts/train_vit.py

5) Evaluate:
python scripts/eval_vit.py --json data/test.json
python scripts/eval_vit.py --json data/manual_test/manual_test.json

## Notes
- The dataset (videos/frames) is not included in this repository.
- manual_test is used as unseen actors for subject-independent evaluation.
