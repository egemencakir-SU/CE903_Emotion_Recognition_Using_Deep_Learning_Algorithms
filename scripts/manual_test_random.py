# manual_test_random.py
# ------------------------------------------------------------
# Random manual test for our multimodal AV Transformer model.
# It picks a random mp4 from ./RAVDESS/Actor_*/ and runs inference.
# Outputs: prediction.json + probs.png + frames_grid.png
# ------------------------------------------------------------

import os
import re
import json
import random
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchaudio
import torchvision
from torchvision import transforms

# -----------------------------
# RAVDESS parsing (same as training)
# -----------------------------
RAVDESS_RE = re.compile(r"(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.(mp4|MP4)$")

EMOTION_ID_TO_NAME = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}

ACTIVE_EMOTIONS = ["calm", "happy", "sad", "angry", "fearful"]
EMO_TO_IDX = {e: i for i, e in enumerate(ACTIVE_EMOTIONS)}
IDX_TO_EMO = {i: e for e, i in EMO_TO_IDX.items()}


def parse_ravdess_filename(path: str) -> Dict[str, int]:
    fname = os.path.basename(path)
    m = RAVDESS_RE.match(fname)
    if not m:
        raise ValueError(f"Not a RAVDESS filename: {fname}")
    parts = list(map(int, m.groups()[:7]))
    return {
        "modality": parts[0],
        "channel": parts[1],
        "emotion": parts[2],
        "intensity": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor": parts[6],
    }


def list_ravdess_mp4(root: str) -> List[str]:
    out = []
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".mp4") and RAVDESS_RE.match(f):
                out.append(os.path.join(r, f))
    return sorted(out)


# -----------------------------
# Video utils
# -----------------------------
def load_video_frames_torchvision(path: str) -> torch.Tensor:
    frames, _, _ = torchvision.io.read_video(path, pts_unit="sec")
    return frames  # [T, H, W, C], uint8


def uniform_sample_indices(num_frames: int, n: int) -> List[int]:
    if num_frames <= 0:
        return [0] * n
    if num_frames < n:
        idxs = list(range(num_frames))
        while len(idxs) < n:
            idxs += list(range(num_frames))
        return idxs[:n]
    step = num_frames / n
    return [min(num_frames - 1, int(i * step)) for i in range(n)]


# -----------------------------
# Audio extraction (mp4 -> wav)
# -----------------------------
def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def ensure_wav_from_mp4(mp4_path: str, cache_dir: str, target_sr: int = 16000) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(mp4_path))[0]
    wav_path = os.path.join(cache_dir, f"{base}_{target_sr}hz_mono.wav")

    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
        return wav_path

    if not have_ffmpeg():
        raise RuntimeError("ffmpeg not found. Install ffmpeg and ensure it's on PATH.")

    cmd = ["ffmpeg", "-y", "-i", mp4_path, "-vn", "-ac", "1", "-ar", str(target_sr), "-loglevel", "error", wav_path]
    subprocess.check_call(cmd)
    return wav_path


# -----------------------------
# Audio preprocessing (Log-Mel)
# -----------------------------
class AudioPreproc(nn.Module):
    def __init__(self, target_sr=16000, n_mels=64, win_ms=25, hop_ms=10):
        super().__init__()
        self.target_sr = target_sr
        win_len = int(target_sr * win_ms / 1000)
        hop_len = int(target_sr * hop_ms / 1000)

        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr,
            n_fft=1024,
            win_length=win_len,
            hop_length=hop_len,
            n_mels=n_mels,
            power=2.0,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, sr, self.target_sr)

        wav = wav / (wav.abs().max() + 1e-8)
        mel = self.melspec(wav)
        mel = self.db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        return mel.squeeze(0)  # [n_mels, T]


def pad_or_crop_mel(mel: torch.Tensor, t_fixed: int) -> torch.Tensor:
    n_mels, T = mel.shape
    if T == t_fixed:
        return mel
    if T > t_fixed:
        return mel[:, :t_fixed]
    pad = torch.zeros(n_mels, t_fixed - T, dtype=mel.dtype)
    return torch.cat([mel, pad], dim=1)


# -----------------------------
# Models (same architecture as training)
# -----------------------------
class AudioTransformer(nn.Module):
    def __init__(self, n_mels=64, d_model=256, n_heads=8, n_layers=4, dropout=0.1, max_len=600):
        super().__init__()
        self.proj = nn.Linear(n_mels, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        # mel: [B, n_mels, T]
        B, M, T = mel.shape
        x = mel.transpose(1, 2)  # [B, T, n_mels]
        x = self.proj(x)         # [B, T, d_model]

        Tcap = min(T, self.pos.size(1))
        x = x[:, :Tcap, :] + self.pos[:, :Tcap, :]
        x = self.enc(x)
        x = self.norm(x)
        return x.mean(dim=1)


class ViTTemporalTransformer(nn.Module):
    def __init__(self, vit_name="vit_small_patch16_224", pretrained=True, n_frames=8,
                 temporal_layers=2, temporal_heads=8, dropout=0.1):
        super().__init__()
        import timm

        self.n_frames = n_frames
        self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        d = self.vit.num_features

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=temporal_heads,
            dim_feedforward=4 * d,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=temporal_layers)

        self.pos = nn.Parameter(torch.zeros(1, n_frames, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.out_dim = d

    def forward_features(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: [B, T, C, H, W]
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        feat = self.vit(x)           # [B*T, d]
        feat = feat.view(B, T, -1)   # [B, T, d]

        feat = feat + self.pos[:, :T, :]
        feat = self.temporal(feat)
        return feat.mean(dim=1)


class AVFusionModel(nn.Module):
    def __init__(self, video_model: ViTTemporalTransformer, audio_model: AudioTransformer,
                 audio_dim=256, num_classes=5, dropout=0.2):
        super().__init__()
        self.video = video_model
        self.audio = audio_model

        vdim = video_model.out_dim
        self.head = nn.Sequential(
            nn.LayerNorm(vdim + audio_dim),
            nn.Dropout(dropout),
            nn.Linear(vdim + audio_dim, num_classes),
        )

    def forward(self, frames: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        v = self.video.forward_features(frames)
        a = self.audio(mel)
        x = torch.cat([v, a], dim=1)
        return self.head(x)


# -----------------------------
# Config (keep defaults aligned with training)
# -----------------------------
@dataclass
class DemoCFG:
    data_root: str = "RAVDESS"
    wav_cache: str = "_wav_cache"
    ckpt_path: str = "best_av_transformer.pt"
    out_dir: str = "manual_test_outputs"

    n_frames: int = 8
    img_size: int = 224
    mel_bins: int = 64
    mel_t_fixed: int = 600

    vit_name: str = "vit_small_patch16_224"
    temporal_layers: int = 2
    temporal_heads: int = 8

    audio_dim: int = 256
    audio_layers: int = 4
    audio_heads: int = 8

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_preprocess(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size), antialias=True),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def pick_random_ravdess_video(root: str) -> str:
    files = list_ravdess_mp4(root)
    if not files:
        raise RuntimeError(f"No mp4 files found under: {root}")
    return random.choice(files)


@torch.no_grad()
def infer_one_video(mp4_path: str, cfg: DemoCFG, model: nn.Module) -> Tuple[Dict, np.ndarray]:
    meta = parse_ravdess_filename(mp4_path)
    true_emo = EMOTION_ID_TO_NAME[meta["emotion"]]
    true_label = true_emo if true_emo in ACTIVE_EMOTIONS else "not_in_active"

    # ---- video preprocess (8 frames) ----
    frames = load_video_frames_torchvision(mp4_path)  # [T, H, W, C]
    T = frames.shape[0]
    idxs = uniform_sample_indices(T, cfg.n_frames)

    tf = build_preprocess(cfg.img_size)

    # select + to CHW
    picked = frames[idxs].permute(0, 3, 1, 2).contiguous()  # [n_frames, C, H, W]
    picked = torch.stack([tf(f) for f in picked], dim=0)    # [n_frames, C, 224, 224]
    picked = picked.unsqueeze(0).to(cfg.device)             # [1, n_frames, C, H, W]

    # ---- audio preprocess (log-mel) ----
    audio_pre = AudioPreproc(target_sr=16000, n_mels=cfg.mel_bins)
    wav_path = ensure_wav_from_mp4(mp4_path, cfg.wav_cache, target_sr=16000)
    wav, sr = torchaudio.load(wav_path)
    wav = wav.squeeze(0)
    mel = audio_pre(wav, sr)                        # [n_mels, T]
    mel = pad_or_crop_mel(mel, cfg.mel_t_fixed)     # [n_mels, fixedT]
    mel = mel.unsqueeze(0).to(cfg.device)           # [1, n_mels, fixedT]

    # ---- forward ----
    logits = model(picked, mel)
    probs = F.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_label = IDX_TO_EMO[pred_idx]
    top3 = probs.argsort()[::-1][:3].tolist()

    report = {
        "video_path": mp4_path,
        "actor": int(meta["actor"]),
        "true_label_if_known": true_label,
        "pred_label": pred_label,
        "pred_conf": float(probs[pred_idx]),
        "probs": {IDX_TO_EMO[i]: float(probs[i]) for i in range(len(ACTIVE_EMOTIONS))},
        "top3": [{"label": IDX_TO_EMO[i], "prob": float(probs[i])} for i in top3],
        "sampled_frame_indices": idxs,
        "wav_path_used": wav_path,
    }
    return report, probs


def save_probs_plot(probs: np.ndarray, out_path: str):
    labels = ACTIVE_EMOTIONS
    x = np.arange(len(labels))
    plt.figure()
    plt.bar(x, probs)
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.ylim(0, 1.0)
    plt.title("Manual test - class probabilities")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_frames_grid(mp4_path: str, cfg: DemoCFG, report: Dict, out_path: str):
    # Create a simple 2x4 grid from the sampled frames (with title text).
    frames = load_video_frames_torchvision(mp4_path)  # [T,H,W,C]
    idxs = report["sampled_frame_indices"]
    picked = frames[idxs].numpy()  # uint8

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle(f"Pred: {report['pred_label']} ({report['pred_conf']:.2f}) | Actor {report['actor']}", fontsize=14)

    for i, ax in enumerate(axes.flatten()):
        img = picked[i]
        ax.imshow(img)
        ax.set_title(f"t={idxs[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def load_model_from_ckpt(cfg: DemoCFG) -> nn.Module:
    ckpt = torch.load(cfg.ckpt_path, map_location=cfg.device)

    # If your checkpoint contains cfg dict, we use it to match architecture automatically.
    ckpt_cfg = ckpt.get("cfg", {})
    vit_name = ckpt_cfg.get("vit_name", cfg.vit_name)
    n_frames = ckpt_cfg.get("n_frames", cfg.n_frames)
    temporal_layers = ckpt_cfg.get("temporal_layers", cfg.temporal_layers)
    temporal_heads = ckpt_cfg.get("temporal_heads", cfg.temporal_heads)

    mel_bins = ckpt_cfg.get("mel_bins", cfg.mel_bins)
    mel_t_fixed = ckpt_cfg.get("mel_t_fixed", cfg.mel_t_fixed)
    audio_dim = ckpt_cfg.get("audio_dim", cfg.audio_dim)
    audio_layers = ckpt_cfg.get("audio_layers", cfg.audio_layers)
    audio_heads = ckpt_cfg.get("audio_heads", cfg.audio_heads)

    video = ViTTemporalTransformer(
        vit_name=vit_name,
        pretrained=False,          # IMPORTANT: in inference we load weights from ckpt
        n_frames=n_frames,
        temporal_layers=temporal_layers,
        temporal_heads=temporal_heads,
    )
    audio = AudioTransformer(
        n_mels=mel_bins,
        d_model=audio_dim,
        n_heads=audio_heads,
        n_layers=audio_layers,
        max_len=mel_t_fixed,
    )
    model = AVFusionModel(video, audio, audio_dim=audio_dim, num_classes=len(ACTIVE_EMOTIONS)).to(cfg.device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def main():
    cfg = DemoCFG()

    os.makedirs(cfg.out_dir, exist_ok=True)

    # pick a random mp4 from dataset
    mp4_path = pick_random_ravdess_video(cfg.data_root)

    # load model
    model = load_model_from_ckpt(cfg)

    # inference
    report, probs = infer_one_video(mp4_path, cfg, model)

    # print summary
    print("\n=== MANUAL TEST (RANDOM SAMPLE) ===")
    print("Video:", report["video_path"])
    print("Actor:", report["actor"])
    print("True (if in active):", report["true_label_if_known"])
    print(f"Pred: {report['pred_label']}  (conf={report['pred_conf']:.4f})")
    print("Top-3:", report["top3"])

    # save outputs
    with open(os.path.join(cfg.out_dir, "prediction.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_probs_plot(probs, os.path.join(cfg.out_dir, "probs.png"))
    save_frames_grid(mp4_path, cfg, report, os.path.join(cfg.out_dir, "frames_grid.png"))

    with open(os.path.join(cfg.out_dir, "selected_video.txt"), "w", encoding="utf-8") as f:
        f.write(report["video_path"] + "\n")

    print("\nSaved outputs to:", cfg.out_dir)
    print(" - prediction.json")
    print(" - probs.png")
    print(" - frames_grid.png")
    print(" - selected_video.txt\n")


if __name__ == "__main__":
    main()
