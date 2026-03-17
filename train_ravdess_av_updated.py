# train_ravdess_av.py

# Architecture:
#   Audio  : HuBERT-base (pretrained, frozen early layers, fine-tune top layers)
#   Video  : ResNet-18 (pretrained ImageNet, fine-tuned at lower LR)
#   Fusion : Cross-modal attention + 3-way gated fusion
#   Head   : 2-layer MLP with dropout
#
# Training:
#   Cosine LR with warm-up
#   Gradient accumulation (effective batch 16)
#   Mixup + label smoothing
#   SpecAugment on HuBERT features
#   Video augmentation : crop, flip, jitter, erasing
#   Class-weighted focal loss with boost for weak classes
#   Early stopping

# Expected layout:   RAVDESS/Video_Song_Actor_XX/Actor_XX/ *.mp4

# classes identification : 01 neutral  02 calm  03 happy  04 sad  05 angry  06 fearful

import os
import glob
import math
import random
from dataclasses import dataclass
from typing import Dict, List
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchaudio
from torchvision.io import read_video
from torchvision import transforms, models
from transformers import HubertModel, Wav2Vec2FeatureExtractor


 
# Constants
class_names = ["neutral", "calm", "happy", "sad", "angry", "fearful"]
emo_id_to_class = {i: i - 1 for i in range(1, 7)}
num_classes = 6


 
# Label parsing
def parse_ravdess(path: str) -> Dict[str, int]:
    base = os.path.splitext(os.path.basename(path))[0]
    parts = base.split("-")
    if len(parts) < 7:
        raise ValueError(f"Invalid RAVDESS filename: {base}")
    modality, vocal, emotion, intensity, statement, repetition, actor = map(int, parts[:7])
    if emotion not in emo_id_to_class:
        raise ValueError(f"Unexpected emotion ID {emotion} in {base}")
    return {
        "modality": modality, "vocal": vocal, "emotion": emotion,
        "intensity": intensity, "statement": statement,
        "repetition": repetition, "actor": actor,
        "y": emo_id_to_class[emotion],
    }


 
# Configuration
 
@dataclass
class Cfg:
    root: str
    subset: str = "Video_Song_Actor_*"

    # Audio
    sample_rate: int = 16000
    audio_sec: float = 4.0
    n_mels: int = 80

    # HuBERT
    hubert_model: str = "facebook/hubert-base-ls960"
    hubert_freeze_layers: int = 8   #first 8 of 12 transformer layers are frozen

    # Video
    frames: int = 8              # reduced for T4 GPU memory
    img_size: int = 112

    # Training
    epochs: int = 60
    batch_size: int = 2          # reduced for T4 GPU memory
    accum_steps: int = 8         # effective batch still = 16
    lr: float = 2e-4
    hubert_lr: float = 1e-5
    backbone_lr: float = 2e-5
    weight_decay: float = 1e-2
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.4

    # Focal loss
    focal_gamma: float = 2.0

    # Augmentation
    spec_freq_mask: int = 12
    spec_time_mask: int = 20

    # Model
    d_model: int = 256
    dropout: float = 0.35
    n_heads: int = 4

    # Early stopping
    patience: int = 12

    # Compat fields for prediction script
    n_fft: int = 1024
    hop_length: int = 320
    win_length: int = 1024


 
# Augmentation helpers
 
class SpecAugment(nn.Module):
    """Frequency and time masking on feature sequences."""
    def __init__(self, freq_mask=12, time_mask=20, n_masks=2):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.n_masks = n_masks

    def forward(self, x):
        # x: (T, D)
        T, D = x.shape
        x = x.clone()
        for _ in range(self.n_masks):
            f = random.randint(0, min(self.freq_mask, D - 1))
            f0 = random.randint(0, D - f)
            x[:, f0:f0 + f] = 0
            t = random.randint(0, min(self.time_mask, T - 1))
            t0 = random.randint(0, T - t)
            x[t0:t0 + t, :] = 0
        return x


def mixup_data(x_audio, x_mask, x_video, y, alpha=0.4):
    if alpha <= 0:
        return x_audio, x_mask, x_video, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)
    B = x_audio.size(0)
    idx = torch.randperm(B, device=x_audio.device)
    return (
        lam * x_audio + (1 - lam) * x_audio[idx],
        x_mask & x_mask[idx],  # intersection for attention mask
        lam * x_video + (1 - lam) * x_video[idx],
        y, y[idx], lam,
    )


 
# Dataset
 
class RAVDESS_MP4_AV(Dataset):
    def __init__(self, cfg: Cfg, paths: List[str], train: bool = True):
        self.cfg = cfg
        self.paths = paths
        self.train = train

        # Video transforms
        if train:
            self.vtfm = transforms.Compose([
                transforms.Resize((cfg.img_size + 16, cfg.img_size + 16)),
                transforms.RandomCrop((cfg.img_size, cfg.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                       saturation=0.15, hue=0.05),
                transforms.ConvertImageDtype(torch.float32),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
            ])
        else:
            self.vtfm = transforms.Compose([
                transforms.Resize((cfg.img_size, cfg.img_size)),
                transforms.ConvertImageDtype(torch.float32),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.paths)

    def _load_audio(self, audio: torch.Tensor, src_sr: int) -> torch.Tensor:
        if audio.ndim == 2:
            if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
                audio = audio.mean(dim=0)
            else:
                audio = audio.mean(dim=1)

        if src_sr and int(src_sr) != self.cfg.sample_rate:
            audio = torchaudio.functional.resample(
                audio, int(src_sr), self.cfg.sample_rate)

        target_len = int(self.cfg.sample_rate * self.cfg.audio_sec)

        if self.train and audio.numel() > target_len:
            max_start = audio.numel() - target_len
            start = random.randint(0, max_start)
            audio = audio[start:start + target_len]
        else:
            audio = audio[:target_len]

        if audio.numel() < target_len:
            audio = F.pad(audio, (0, target_len - audio.numel()))

        if self.train:
            noise_level = random.uniform(0.0, 0.008)
            audio = audio + noise_level * torch.randn_like(audio)

        return audio

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        T = video.shape[0]
        if T == 0:
            raise ValueError("Video contains no frames")

        if self.train and T > self.cfg.frames:
            base_idx = torch.linspace(0, T - 1, steps=self.cfg.frames)
            jitter = torch.rand(self.cfg.frames) * max(1, T / self.cfg.frames * 0.5)
            idx = (base_idx + jitter).clamp(0, T - 1).long()
        else:
            idx = torch.linspace(0, T - 1, steps=self.cfg.frames).long()

        frames = video[idx].permute(0, 3, 1, 2)
        frames = self.vtfm(frames)
        return frames

    def __getitem__(self, index: int):
        path = self.paths[index]
        meta = parse_ravdess(path)

        video, audio, info = read_video(path, pts_unit="sec")
        src_sr = info.get("audio_fps", self.cfg.sample_rate)

        waveform = self._load_audio(audio, int(src_sr))
        frames = self._sample_frames(video)

        return {
            "waveform": waveform,
            "frames": frames,
            "y": torch.tensor(meta["y"], dtype=torch.long),
            "actor": torch.tensor(meta["actor"], dtype=torch.long),
        }


 
# Collate
 
def collate(batch):
    waveforms = [b["waveform"] for b in batch]
    max_len = max(w.numel() for w in waveforms)

    audio_x = torch.zeros(len(batch), max_len)
    audio_mask = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, w in enumerate(waveforms):
        L = w.numel()
        audio_x[i, :L] = w
        audio_mask[i, :L] = 1

    return {
        "audio_x": audio_x,
        "audio_mask": audio_mask,
        "video_x": torch.stack([b["frames"] for b in batch]),
        "y": torch.stack([b["y"] for b in batch]),
        "actor": torch.stack([b["actor"] for b in batch]),
    }


 
# Model: Audio Encoder — HuBERT-base
 
class HuBERTAudioEncoder(nn.Module):
    """
    HuBERT-base pretrained encoder.
    Freezes CNN feature extractor and first N transformer layers.
    Uses learnable weighted sum of all hidden layers.
    """
    def __init__(self, model_name="facebook/hubert-base-ls960",
                 d=256, freeze_layers=8):
        super().__init__()
        self.hubert = HubertModel.from_pretrained(model_name)
        self.hubert_dim = self.hubert.config.hidden_size  # 768

        # Freeze feature extractor (CNN) entirely
        for p in self.hubert.feature_extractor.parameters():
            p.requires_grad = False
        for p in self.hubert.feature_projection.parameters():
            p.requires_grad = False

        # Freeze first N transformer layers
        for i, layer in enumerate(self.hubert.encoder.layers):
            if i < freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False

        # Learnable weighted sum of all hidden states
        n_layers = self.hubert.config.num_hidden_layers + 1
        self.layer_weights = nn.Parameter(torch.ones(n_layers) / n_layers)

        self.proj = nn.Sequential(
            nn.Linear(self.hubert_dim, d),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.Tanh(),
            nn.Linear(d // 4, 1),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, waveform, attention_mask):
        outputs = self.hubert(
            input_values=waveform,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden_states = outputs.hidden_states
        stacked = torch.stack(hidden_states, dim=0)  # (n_layers, B, T, 768)
        w = torch.softmax(self.layer_weights, dim=0)
        weighted = (stacked * w.view(-1, 1, 1, 1)).sum(dim=0)

        h = self.proj(weighted)
        attn_w = torch.softmax(self.attn_pool(h), dim=1)
        pooled = (h * attn_w).sum(dim=1)
        return self.norm(pooled)


 
# Model: Video Encoder — ResNet-18
 
class VideoEncoder(nn.Module):
    def __init__(self, d=256, pretrained=True):
        super().__init__()
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.proj = nn.Sequential(
            nn.Linear(512, d),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.temp_attn = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.Tanh(),
            nn.Linear(d // 4, 1),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, frames):
        B, F, C, H, W = frames.shape
        x = frames.view(B * F, C, H, W)
        h = self.backbone(x).flatten(1)
        h = self.proj(h)
        h = h.view(B, F, -1)
        attn_w = torch.softmax(self.temp_attn(h), dim=1)
        pooled = (h * attn_w).sum(dim=1)
        return self.norm(pooled)


 
# Model Cross-modal Attention Fusion
 
class CrossModalFusion(nn.Module):
    def __init__(self, d=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.a2v = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                         batch_first=True)
        self.v2a = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                         batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 3),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, a, v):
        a_seq, v_seq = a.unsqueeze(1), v.unsqueeze(1)
        a2v_out, _ = self.a2v(a_seq, v_seq, v_seq)
        v2a_out, _ = self.v2a(v_seq, a_seq, a_seq)

        a_enh = a + a2v_out.squeeze(1)
        v_enh = v + v2a_out.squeeze(1)
        joint = a_enh * v_enh

        cat = torch.cat([a_enh, v_enh, joint], dim=-1)
        weights = torch.softmax(self.gate(cat), dim=-1)

        fused = (weights[:, 0:1] * a_enh +
                 weights[:, 1:2] * v_enh +
                 weights[:, 2:3] * joint)
        return self.norm(fused), weights


 
# Full AVNet
 
class AVNet(nn.Module):
    def __init__(self, n_mels=80, d=256, num_classes=6, dropout=0.35,
                 pretrained_video=True,
                 hubert_model="facebook/hubert-base-ls960",
                 hubert_freeze_layers=8):
        super().__init__()
        self.audio = HuBERTAudioEncoder(hubert_model, d, hubert_freeze_layers)
        self.video = VideoEncoder(d, pretrained=pretrained_video)
        self.fuse = CrossModalFusion(d, n_heads=4, dropout=0.1)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d // 2, num_classes),
        )

    def forward(self, audio_x, audio_mask, video_x):
        a = self.audio(audio_x, audio_mask)
        v = self.video(video_x)
        fused, weights = self.fuse(a, v)
        logits = self.head(fused)
        return logits, weights


 
# Focal Loss
 
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets, weight=self.weight,
            label_smoothing=self.label_smoothing, reduction="none",
        )
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


 
# LR Scheduler
 
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.min_lr = min_lr

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs)
            scale = 0.5 * (1 + math.cos(math.pi * progress))
            scale = max(scale, self.min_lr / max(self.base_lrs))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale


 
# Training utilities
 
def compute_class_weights(paths: List[str], device="cpu") -> torch.Tensor:
    counts = Counter()
    for p in paths:
        try:
            counts[parse_ravdess(p)["y"]] += 1
        except ValueError:
            continue
    total = sum(counts.values())
    weights = torch.zeros(num_classes)
    for c in range(num_classes):
        weights[c] = total / (num_classes * counts[c]) if counts[c] > 0 else 1.0

    # Extra boost for historically weak classes
    # happy(2)=30%, angry(4)=40%, fearful(5)=20% in your baseline
    boost = {2: 1.3, 4: 1.2, 5: 1.5}
    for cls_id, factor in boost.items():
        weights[cls_id] *= factor

    return weights.to(device)


def run_epoch(model, loader, opt, device, cfg, criterion,
              train=True, epoch=0):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    n_batches = len(loader)

    if train and opt:
        opt.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        audio_x = batch["audio_x"].to(device)
        audio_mask = batch["audio_mask"].to(device)
        video_x = batch["video_x"].to(device)
        y = batch["y"].to(device)

        if train and cfg.mixup_alpha > 0:
            audio_x, audio_mask, video_x, y_a, y_b, lam = mixup_data(
                audio_x, audio_mask, video_x, y, cfg.mixup_alpha)
        else:
            y_a, y_b, lam = y, y, 1.0

        with torch.set_grad_enabled(train):
            logits, _ = model(audio_x, audio_mask, video_x)
            if lam < 1.0:
                loss = (lam * criterion(logits, y_a) +
                        (1 - lam) * criterion(logits, y_b))
            else:
                loss = criterion(logits, y)

            if train:
                (loss / cfg.accum_steps).backward()
                if (step + 1) % cfg.accum_steps == 0 or (step + 1) == n_batches:
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)

        bs = audio_x.size(0)
        loss_sum += loss.item() * bs
        preds = logits.argmax(1)
        if lam == 1.0:
            correct += (preds == y).sum().item()
        else:
            correct += (lam * (preds == y_a).float() +
                        (1 - lam) * (preds == y_b).float()).sum().item()
        total += bs

        # Progress every 50 batches
        if (step + 1) % 50 == 0 or (step + 1) == n_batches:
            mode = "train" if train else "eval "
            print(f"  [{mode}] {step+1}/{n_batches} | "
                  f"loss {loss_sum/total:.4f} acc {correct/total:.3f}",
                  flush=True)

    return loss_sum / max(total, 1), correct / max(total, 1)


def evaluate_per_class(model, loader, device):
    model.eval()
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            audio_x = batch["audio_x"].to(device)
            audio_mask = batch["audio_mask"].to(device)
            video_x = batch["video_x"].to(device)
            y = batch["y"].to(device)

            logits, _ = model(audio_x, audio_mask, video_x)
            preds = logits.argmax(1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

            for i in range(y.size(0)):
                cls = y[i].item()
                class_total[cls] += 1
                if preds[i].item() == cls:
                    class_correct[cls] += 1

    print("\n  Per-class accuracy:")
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = class_correct[c] / class_total[c]
            print(f"    {class_names[c]:>8s}: {acc:.3f}  "
                  f"({class_correct[c]}/{class_total[c]})")

    total_correct = sum(class_correct)
    total_samples = sum(class_total)
    overall = total_correct / max(total_samples, 1)
    print(f"    {'Overall':>8s}: {overall:.3f}  "
          f"({total_correct}/{total_samples})")

    # Print confusion matrix
    print("\n  Confusion matrix (rows=true, cols=pred):")
    header = "         " + "".join(f"{n[:4]:>6s}" for n in class_names)
    print(header)
    cm = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1
    for c in range(num_classes):
        row = f"    {class_names[c]:>4s} " + "".join(f"{cm[c][j]:6d}" for j in range(num_classes))
        print(row)

    return class_correct, class_total


def actor_split_paths(paths: List[str], test_actors: set):
    train, test = [], []
    for p in paths:
        try:
            meta = parse_ravdess(p)
            if meta["emotion"] not in emo_id_to_class:
                continue  # skip emotions not in our set (e.g. surprise, disgust from speech)
            (test if meta["actor"] in test_actors else train).append(p)
        except ValueError:
            continue
    return sorted(train), sorted(test)


 
# Entry point
 
if __name__ == "__main__":
    import sys

    # ---- Google Drive paths ----
    DRIVE_PROJECT = "/content/drive/MyDrive/RAVDESS_Project"
    DRIVE_RESULTS = os.path.join(DRIVE_PROJECT, "results")
    os.makedirs(DRIVE_RESULTS, exist_ok=True)

    # Use local SSD if --local flag is passed (much faster I/O)
    if "--local" in sys.argv:
        DRIVE_DATA = "/content/RAVDESS_local/RAVDESS"
        print("Using LOCAL disk for data (fast I/O)")
    else:
        DRIVE_DATA = os.path.join(DRIVE_PROJECT, "RAVDESS", "RAVDESS")
        print("Using Google Drive for data (slower I/O)")

    print(f"Data path: {DRIVE_DATA}")
    print(f"Results:   {DRIVE_RESULTS}")

    cfg = Cfg(
        root=DRIVE_DATA,
        subset="Video_Song_Actor_*",
    )

    # Search for mp4 files — handle different folder structures
    all_paths = glob.glob(os.path.join(cfg.root, cfg.subset, "Actor_*", "*.mp4"))
    if not all_paths:
        all_paths = glob.glob(os.path.join(cfg.root, cfg.subset, "*.mp4"))
    if not all_paths:
        # Direct Actor_XX folders (no Video_Song_Actor wrapper)
        all_paths = glob.glob(os.path.join(cfg.root, "Actor_*", "*.mp4"))
    if not all_paths:
        # Try recursive search as fallback
        all_paths = glob.glob(os.path.join(cfg.root, "**", "*.mp4"), recursive=True)
    if not all_paths:
        raise FileNotFoundError(
            f"No MP4 files found under {cfg.root}\n"
            "Run setup_colab.py first to download the dataset.")

    # Filter for Video_Song files only:
    #   Filename format: modality-vocal-emotion-intensity-statement-repetition-actor.mp4
    #   vocal=02 means song (vocal=01 means speech)
    #   modality=01 means full AV (modality=02 means video-only)
    # We want: modality=01 (AV) and vocal=02 (song)
    song_av_paths = []
    for p in all_paths:
        base = os.path.splitext(os.path.basename(p))[0]
        parts = base.split("-")
        if len(parts) >= 7:
            modality, vocal = int(parts[0]), int(parts[1])
            if vocal == 2 and modality == 1:  # song + audio-visual
                song_av_paths.append(p)

    if not song_av_paths:
        print(f"WARNING: No song AV files found. Using all {len(all_paths)} files.")
        song_av_paths = all_paths
    else:
        print(f"Filtered: {len(song_av_paths)} song AV files "
              f"(from {len(all_paths)} total)")

    all_paths = song_av_paths

    print(f"Found {len(all_paths)} MP4 files")

    # Note: RAVDESS has NO song files for Actor 18 (by design).
    # Total Video_Song files = 44 trials × 23 actors = 2024
    test_actors = {21, 22, 23, 24}
    train_paths, test_paths = actor_split_paths(all_paths, test_actors)
    # Verify Actor 18 is absent
    a18 = [p for p in all_paths if "Actor_18" in p or "-18.mp4" in p]
    if a18:
        print(f"Note: Found {len(a18)} Actor_18 files (unexpected for Video_Song)")
    else:
        print("Note: Actor 18 has no song files (this is normal for RAVDESS)")
    print(f"Train: {len(train_paths)} | Test: {len(test_paths)}")

    train_counts = Counter(parse_ravdess(p)["y"] for p in train_paths)
    test_counts = Counter(parse_ravdess(p)["y"] for p in test_paths)
    print("\nClass distribution:")
    for c in range(num_classes):
        print(f"  {class_names[c]:>8s}: train={train_counts.get(c, 0):3d}  "
              f"test={test_counts.get(c, 0):3d}")

    train_ds = RAVDESS_MP4_AV(cfg, train_paths, train=True)
    test_ds = RAVDESS_MP4_AV(cfg, test_paths, train=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=collate, num_workers=0, pin_memory=True)
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=collate, num_workers=0, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")

    model = AVNet(
        n_mels=cfg.n_mels, d=cfg.d_model, num_classes=num_classes,
        dropout=cfg.dropout, pretrained_video=True,
        hubert_model=cfg.hubert_model,
        hubert_freeze_layers=cfg.hubert_freeze_layers,
    ).to(device)

    # 3 param groups with different LRs
    hubert_params = list(model.audio.hubert.parameters())
    hubert_ids = {id(p) for p in hubert_params}
    video_bb_params = list(model.video.backbone.parameters())
    video_ids = {id(p) for p in video_bb_params}
    other_params = [p for p in model.parameters()
                    if id(p) not in hubert_ids and id(p) not in video_ids]
    hubert_trainable = [p for p in hubert_params if p.requires_grad]

    opt = torch.optim.AdamW([
        {"params": hubert_trainable, "lr": cfg.hubert_lr},
        {"params": video_bb_params, "lr": cfg.backbone_lr},
        {"params": other_params, "lr": cfg.lr},
    ], weight_decay=cfg.weight_decay)

    scheduler = WarmupCosineScheduler(opt, cfg.warmup_epochs, cfg.epochs)
    class_weights = compute_class_weights(train_paths, device)
    print(f"Class weights: {class_weights.cpu().numpy().round(2)}")

    # Paths for saving
    model_path = os.path.join(DRIVE_RESULTS, "best_model_song.pt")
    log_path = os.path.join(DRIVE_RESULTS, "training_log.txt")

    criterion = FocalLoss(
        gamma=cfg.focal_gamma, weight=class_weights,
        label_smoothing=cfg.label_smoothing)

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_p:,} total, {train_p:,} trainable")
    print(f"\nSaving results to: {DRIVE_RESULTS}")
    print(f"Starting training for {cfg.epochs} epochs...\n")

    # Open log file
    log_file = open(log_path, "w")
    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"Config: frames={cfg.frames}, img_size={cfg.img_size}, "
        f"audio_sec={cfg.audio_sec}, d_model={cfg.d_model}")
    log(f"HuBERT: {cfg.hubert_model}, freeze_layers={cfg.hubert_freeze_layers}")
    log(f"Training: epochs={cfg.epochs}, batch={cfg.batch_size}x{cfg.accum_steps}, "
        f"lr={cfg.lr}, mixup={cfg.mixup_alpha}, focal_gamma={cfg.focal_gamma}")
    log(f"Parameters: {total_p:,} total, {train_p:,} trainable")
    log(f"Class weights: {class_weights.cpu().numpy().round(2)}")
    log("")

    best_acc = 0.0
    patience_counter = 0

    for epoch in range(1, cfg.epochs + 1):
        scheduler.step(epoch - 1)
        lr_main = opt.param_groups[2]["lr"]

        tr_loss, tr_acc = run_epoch(
            model, train_loader, opt, device, cfg, criterion, train=True)
        te_loss, te_acc = run_epoch(
            model, test_loader, None, device, cfg, criterion, train=False)

        improved = ""
        if te_acc > best_acc:
            best_acc = te_acc
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
            improved = " SAVED"
        else:
            patience_counter += 1

        log(
            f"Epoch {epoch:02d}/{cfg.epochs} | lr {lr_main:.2e} | "
            f"train {tr_loss:.4f}/{tr_acc:.3f} | "
            f"test {te_loss:.4f}/{te_acc:.3f} | "
            f"best {best_acc:.3f}{improved}")

        if epoch % 10 == 0 or patience_counter >= cfg.patience:
            ckpt = torch.load(model_path, map_location=device)
            model.load_state_dict(ckpt)
            evaluate_per_class(model, test_loader, device)

        if patience_counter >= cfg.patience:
            log(f"\nEarly stopping at epoch {epoch}")
            break

    # ---- Final evaluation ----
    log("\n" + "=" * 60)
    log("FINAL EVALUATION (best checkpoint)")
    log("=" * 60)
    model.load_state_dict(
        torch.load(model_path, map_location=device))
    class_correct, class_total = evaluate_per_class(model, test_loader, device)

    # Save final results summary
    summary_path = os.path.join(DRIVE_RESULTS, "final_results.txt")
    with open(summary_path, "w") as f:
        f.write("RAVDESS Video_Song — Audio-Visual Emotion Recognition\n")
        f.write(f"Model: HuBERT-base + ResNet-18 + CrossModal Fusion\n")
        f.write(f"Parameters: {total_p:,} total, {train_p:,} trainable\n")
        f.write(f"Best test accuracy: {best_acc:.3f}\n\n")
        f.write("Per-class results:\n")
        f.write(f"{'Emotion':>10s} | {'Accuracy':>8s} | {'Correct':>7s} / {'Total':>5s}\n")
        f.write("-" * 45 + "\n")
        for c in range(num_classes):
            acc = class_correct[c] / class_total[c] if class_total[c] > 0 else 0
            f.write(f"{class_names[c]:>10s} | {acc:>8.3f} | {class_correct[c]:>7d} / {class_total[c]:>5d}\n")
        overall = sum(class_correct) / max(sum(class_total), 1)
        f.write("-" * 45 + "\n")
        f.write(f"{'Overall':>10s} | {overall:>8.3f} | {sum(class_correct):>7d} / {sum(class_total):>5d}\n")

    log_file.close()

    log_msg = (
        f"\n Training complete Best test accuracy: {best_acc:.3f}\n"
        f"\n All results saved to Google Drive:\n"
        f"  Model:   {model_path}\n"
        f"  Log:     {log_path}\n"
        f"  Results: {summary_path}\n"
    )
    print(log_msg)