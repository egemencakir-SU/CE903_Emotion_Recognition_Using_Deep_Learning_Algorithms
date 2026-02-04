# train_ravdess_av_song.py
#
# Audio-visual emotion recognition using the RAVDESS Video_Song subset.
#
# This script trains an end-to-end model that processes both audio and video
# streams extracted directly from MP4 files. The intent is to keep the pipeline
# simple, transparent, and easy to reason about, rather than overly optimized.
#
# Expected dataset layout:
#   RAVDESS/
#     Video_Song_Actor_XX/
#       Actor_XX/
#         *.mp4
#
# Each MP4 contains both the facial video and the sung audio.
#
# Evaluation protocol:
#   Actor-independent split
#   Training actors: 1–20
#   Testing actors: 21–24
#
# Emotion classes used (Video_Song subset):
#   01 neutral
#   02 calm
#   03 happy
#   04 sad
#   05 angry
#   06 fearful

import os
import glob
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchaudio
from torchvision.io import read_video
from torchvision import transforms


# ------------------------------------------------------------
# Label parsing
# ------------------------------------------------------------
# RAVDESS encodes all labels directly in the filename.
#
# Example:
#   01-02-05-02-01-01-24.mp4
#
# Fields:
#   modality - vocal - emotion - intensity - statement - repetition - actor
#
# This function extracts those values and converts emotion IDs into
# zero-based class indices.

EMO_ID_TO_CLASS = {i: i - 1 for i in range(1, 7)}
NUM_CLASSES = 6


def parse_ravdess(path: str) -> Dict[str, int]:
    """
    Parse metadata and emotion label from a RAVDESS filename.
    """
    base = os.path.splitext(os.path.basename(path))[0]
    parts = base.split("-")

    if len(parts) < 7:
        raise ValueError(f"Invalid RAVDESS filename: {base}")

    modality, vocal, emotion, intensity, statement, repetition, actor = map(int, parts[:7])

    if emotion not in EMO_ID_TO_CLASS:
        raise ValueError(f"Unexpected emotion ID {emotion} in {base}")

    return {
        "modality": modality,
        "vocal": vocal,
        "emotion": emotion,
        "intensity": intensity,
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
        "y": EMO_ID_TO_CLASS[emotion],
    }


# ------------------------------------------------------------
# Configuration container
# ------------------------------------------------------------
@dataclass
class Cfg:
    root: str
    sample_rate: int = 16000
    audio_sec: float = 3.5
    n_mels: int = 64
    frames: int = 8
    img_size: int = 112
    subset: str = "Video_Song_Actor_*"


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------
class RAVDESS_MP4_AV(Dataset):
    """
    Dataset that loads MP4 files and returns synchronized audio
    and video features suitable for batching.
    """

    def __init__(self, cfg: Cfg, paths: List[str]):
        self.cfg = cfg
        self.paths = paths

        self.vtfm = transforms.Compose([
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_mels=cfg.n_mels,
            n_fft=1024,
            hop_length=320,
            win_length=1024,
        )

    def __len__(self):
        return len(self.paths)

    def _audio_to_logmel(self, audio: torch.Tensor, src_sr: int) -> torch.Tensor:
        """
        Convert raw waveform into a fixed-length log-mel spectrogram.
        """

        if audio.ndim == 2:
            if audio.shape[0] <= 8:
                audio = audio.mean(dim=0)
            else:
                audio = audio.mean(dim=1)
        elif audio.ndim != 1:
            raise ValueError(f"Unexpected audio shape {audio.shape}")

        if src_sr and src_sr != self.cfg.sample_rate:
            audio = torchaudio.functional.resample(
                audio, src_sr, self.cfg.sample_rate
            )

        target_len = int(self.cfg.sample_rate * self.cfg.audio_sec)
        if audio.numel() < target_len:
            audio = F.pad(audio, (0, target_len - audio.numel()))
        else:
            audio = audio[:target_len]

        mel = self.melspec(audio)
        mel = torch.log(mel.clamp_min(1e-6))
        return mel

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        """
        Uniformly sample frames from the full video duration.
        """
        T = video.shape[0]
        if T == 0:
            raise ValueError("Video contains no frames")

        idx = torch.linspace(0, T - 1, steps=self.cfg.frames).long()
        frames = video[idx]
        frames = frames.permute(0, 3, 1, 2)
        frames = self.vtfm(frames)
        return frames

    def __getitem__(self, index: int):
        path = self.paths[index]
        meta = parse_ravdess(path)

        video, audio, info = read_video(path, pts_unit="sec")
        src_sr = info.get("audio_fps", self.cfg.sample_rate)

        mel = self._audio_to_logmel(audio, src_sr)
        frames = self._sample_frames(video)

        return {
            "mel": mel,
            "frames": frames,
            "y": torch.tensor(meta["y"], dtype=torch.long),
            "actor": torch.tensor(meta["actor"], dtype=torch.long),
        }


# ------------------------------------------------------------
# Collate function
# ------------------------------------------------------------
def collate(batch):
    """
    Pad variable-length audio sequences and stack video tensors.
    """
    mels = [b["mel"].transpose(0, 1) for b in batch]
    lengths = torch.tensor([m.shape[0] for m in mels])

    maxT = lengths.max().item()
    M = mels[0].shape[1]

    audio_x = torch.zeros(len(batch), maxT, M)
    audio_pad = torch.ones(len(batch), maxT, dtype=torch.bool)

    for i, m in enumerate(mels):
        T = m.shape[0]
        audio_x[i, :T] = m
        audio_pad[i, :T] = False

    return {
        "audio_x": audio_x,
        "audio_pad": audio_pad,
        "video_x": torch.stack([b["frames"] for b in batch]),
        "y": torch.stack([b["y"] for b in batch]),
        "actor": torch.stack([b["actor"] for b in batch]),
    }


# ------------------------------------------------------------
# Model components
# ------------------------------------------------------------
class AudioCNN(nn.Module):
    """
    Audio encoder that maps log-mel spectrograms
    to a fixed-dimensional embedding.
    """

    def __init__(self, n_mels=64, d=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, 128, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, d, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad):
        x = x.transpose(1, 2)
        h = self.conv(x).transpose(1, 2)

        valid = (~pad).float()
        pooled = (h * valid.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / valid.sum(dim=1, keepdim=True).clamp_min(1)

        return self.norm(pooled)


class VideoCNN(nn.Module):
    """
    Video encoder that processes sampled frames
    and averages features across time.
    """

    def __init__(self, d=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, frames):
        B, F, C, H, W = frames.shape
        x = frames.view(B * F, C, H, W)
        h = self.cnn(x).flatten(1)
        h = self.proj(h)
        h = h.view(B, F, -1).mean(dim=1)
        return self.norm(h)


class GatedFusion(nn.Module):
    """
    Learns a soft weighting between audio and video embeddings.
    """

    def __init__(self, d=256):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

    def forward(self, a, v):
        w = torch.softmax(self.gate(torch.cat([a, v], dim=-1)), dim=-1)
        fused = w[:, 0:1] * a + w[:, 1:2] * v
        return fused, w


class AVNet(nn.Module):
    """
    Full audio-visual emotion recognition model.
    """

    def __init__(self, n_mels=64, d=256, num_classes=6):
        super().__init__()
        self.audio = AudioCNN(n_mels, d)
        self.video = VideoCNN(d)
        self.fuse = GatedFusion(d)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(d, num_classes),
        )

    def forward(self, audio_x, audio_pad, video_x):
        a = self.audio(audio_x, audio_pad)
        v = self.video(video_x)
        fused, weights = self.fuse(a, v)
        logits = self.head(fused)
        return logits, weights


# ------------------------------------------------------------
# Training and evaluation
# ------------------------------------------------------------
def run_epoch(model, loader, opt, device, train=True):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0

    for batch in loader:
        audio_x = batch["audio_x"].to(device)
        audio_pad = batch["audio_pad"].to(device)
        video_x = batch["video_x"].to(device)
        y = batch["y"].to(device)

        if train:
            opt.zero_grad(set_to_none=True)

        logits, _ = model(audio_x, audio_pad, video_x)
        loss = F.cross_entropy(logits, y)

        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)

    return loss_sum / total, correct / total


def actor_split_paths(paths: List[str], test_actors: set):
    """
    Split file paths so that actors do not overlap
    between training and testing.
    """
    train, test = [], []
    for p in paths:
        try:
            meta = parse_ravdess(p)
            if meta["actor"] in test_actors:
                test.append(p)
            else:
                train.append(p)
        except ValueError:
            continue
    return sorted(train), sorted(test)


# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
if __name__ == "__main__":
    cfg = Cfg(
        root="/home/aniket/ravdness_av/RAVDESS",
        subset="Video_Song_Actor_*",
        frames=4,
        img_size=96,
    )

    all_paths = glob.glob(os.path.join(cfg.root, cfg.subset, "Actor_*", "*.mp4"))
    if not all_paths:
        raise FileNotFoundError("No MP4 files found. Check dataset path.")

    test_actors = {21, 22, 23, 24}
    train_paths, test_paths = actor_split_paths(all_paths, test_actors)

    train_ds = RAVDESS_MP4_AV(cfg, train_paths)
    test_ds = RAVDESS_MP4_AV(cfg, test_paths)

    train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, collate_fn=collate)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AVNet(cfg.n_mels, 256, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    for epoch in range(1, 11):
        tr_loss, tr_acc = run_epoch(model, train_loader, opt, device, train=True)
        te_loss, te_acc = run_epoch(model, test_loader, opt, device, train=False)
        print(
            f"Epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
            f"test loss {te_loss:.4f} acc {te_acc:.3f}"
        )

