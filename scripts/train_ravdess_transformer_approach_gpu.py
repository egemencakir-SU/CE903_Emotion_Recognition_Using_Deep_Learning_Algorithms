# CE903 - RAVDESS Audio+Video Emotion Recognition (Transformer-only)
#
# In this script, I implemented a Transformer-only multimodal pipeline for emotion recognition on RAVDESS.
# My goal was to keep the architecture modern (ViT + Transformer encoders) and also make training stable
# even when the batch size is extremely small (batch_size=1). For that reason I focused on:
#
# 1) Actor-disjoint split: I wanted a fair generalisation test, so I split by actor IDs.
# 2) Class imbalance handling: I observed that some classes like sad/fearful can be harder, so I combined:
#    - Oversampling (WeightedRandomSampler with manual boost)
#    - Class-Balanced Focal Loss (effective number of samples)
# 3) Gradient accumulation: With batch_size=1, gradients can be noisy, so I used accumulation to simulate
#    a larger effective batch size without needing more GPU memory.
# 4) Macro-F1 checkpointing: Accuracy can look OK but still ignore weaker classes, so I save best model by macro-F1.
#
# I intentionally kept the code in a single file (training + evaluation + plotting) because it is easier
# to reproduce and to submit for coursework. I also tried to keep the preprocessing pipeline consistent with
# other baseline models in the group report (same split idea, same resizing, etc.).
#
# IMPORTANT: I did NOT change the algorithmic flow of the uploaded final script; I only added detailed comments.

import os
import re
import json
import shutil
import random
import subprocess
from dataclasses import dataclass
from typing import List, Dict
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchaudio
import torchvision
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support, f1_score


# -----------------------------
# RAVDESS filename parsing
# -----------------------------
# RAVDESS files follow a strict naming convention:
# 02-01-06-01-02-01-12.mp4 etc.
# I used a regex so I can reliably extract fields like:
# modality, channel, emotion ID, intensity, actor ID, etc.
RAVDESS_RE = re.compile(r"(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.(mp4|MP4)$")

# Emotion ID mapping (RAVDESS standard):
# 1 neutral, 2 calm, 3 happy, 4 sad, 5 angry, 6 fearful, 7 disgust, 8 surprised
# In this project, we only used a subset (song-only and 5 emotions).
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

# For consistency with the group scope (and to keep the classification focused),
# I kept only 5 emotions (and dropped neutral).
ACTIVE_EMOTIONS = ["calm", "happy", "sad", "angry", "fearful"]
EMO_TO_IDX = {e: i for i, e in enumerate(ACTIVE_EMOTIONS)}


def parse_ravdess_filename(path: str) -> Dict[str, int]:
    """
    I wrote this helper to parse the RAVDESS filename and return all the important integers.
    This avoids any manual label file and keeps everything reproducible from the raw dataset structure.
    """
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
    """
    I used os.walk to recursively find all mp4 files that match the RAVDESS naming pattern.
    Sorting makes the results deterministic (important for debugging).
    """
    out = []
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".mp4") and RAVDESS_RE.match(f):
                out.append(os.path.join(r, f))
    return sorted(out)


def set_seed(seed: int):
    """
    I set seeds for Python, NumPy, and PyTorch so that my split and training behaviour
    is as reproducible as possible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def actor_disjoint_split(files: List[str], seed: int = 42, train_ratio=0.70, val_ratio=0.15):
    """
    Actor-disjoint split:
    I considered this critical because the same actor appears in many clips.
    If I randomly split by samples, the model can overfit actor-specific patterns (face/voice),
    and the test accuracy becomes artificially high.

    So here, I group by actor ID and then split actors into train/val/test sets.
    """
    random.seed(seed)
    actor_to_files: Dict[int, List[str]] = {}
    for f in files:
        a = parse_ravdess_filename(f)["actor"]
        actor_to_files.setdefault(a, []).append(f)

    actors = sorted(actor_to_files.keys())
    random.shuffle(actors)

    n = len(actors)
    n_train = max(1, int(train_ratio * n))
    n_val = max(1, int(val_ratio * n))

    # I enforced minimum actors for each split so that test/val are not empty.
    n_train = min(n_train, n - 2)
    n_val = min(n_val, n - n_train - 1)

    train_actors = set(actors[:n_train])
    val_actors = set(actors[n_train:n_train + n_val])
    test_actors = set(actors[n_train + n_val:])

    def collect(a_set):
        out_local = []
        for a in a_set:
            out_local.extend(actor_to_files[a])
        return sorted(out_local)

    return collect(train_actors), collect(val_actors), collect(test_actors)


# -----------------------------
# Video utils
# -----------------------------
def load_video_frames_torchvision(path: str) -> torch.Tensor:
    """
    I used torchvision.io.read_video because it is simple and works directly on mp4.
    It returns frames as a tensor with shape [T, H, W, C].
    """
    frames, _, _ = torchvision.io.read_video(path, pts_unit="sec")
    return frames


def uniform_sample_indices(num_frames: int, n: int) -> List[int]:
    """
    I needed a consistent way to sample a fixed number of frames from videos,
    because Transformer models (and batching) require fixed-length inputs.

    Approach:
    - If the video is shorter than n frames, I repeat frames to reach n.
    - If it is longer, I sample uniformly across the time axis.
    """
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
    """
    RAVDESS audio is embedded in mp4, so I used ffmpeg to extract audio tracks to wav.
    This helper checks if ffmpeg exists on PATH.
    """
    return shutil.which("ffmpeg") is not None


def ensure_wav_from_mp4(mp4_path: str, cache_dir: str, target_sr: int = 16000) -> str:
    """
    I cached extracted wav files to avoid re-running ffmpeg every epoch (huge speed-up).
    - target_sr=16000 is typical for speech tasks.
    - mono audio (ac=1) simplifies downstream processing.
    """
    os.makedirs(cache_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(mp4_path))[0]
    wav_path = os.path.join(cache_dir, f"{base}_{target_sr}hz_mono.wav")

    # If it is already cached, reuse.
    if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
        return wav_path

    if not have_ffmpeg():
        raise RuntimeError("ffmpeg not found. Install ffmpeg and ensure it's on PATH.")

    # -vn: disable video, only audio
    cmd = ["ffmpeg", "-y", "-i", mp4_path, "-vn", "-ac", "1", "-ar", str(target_sr), "-loglevel", "error", wav_path]
    subprocess.check_call(cmd)
    return wav_path


# -----------------------------
# Audio preprocessing (Log-Mel)
# -----------------------------
class AudioPreproc(nn.Module):
    """
    I implemented a small preprocessing module for audio:
    - resample to 16kHz
    - normalise amplitude
    - log-mel spectrogram
    - standardise (zero mean, unit variance)
    This gives me a stable input representation for the Audio Transformer encoder.
    """
    def __init__(self, target_sr=16000, n_mels=64, win_ms=25, hop_ms=10):
        super().__init__()
        self.target_sr = target_sr
        win_len = int(target_sr * win_ms / 1000)
        hop_len = int(target_sr * hop_ms / 1000)

        # I used mel spectrogram because it is widely used for speech / emotion tasks.
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sr,
            n_fft=1024,
            win_length=win_len,
            hop_length=hop_len,
            n_mels=n_mels,
            power=2.0,
        )
        # Convert to dB scale (log-like)
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

    def forward(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        # Ensure [1, T] shape for torchaudio transforms.
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        # Resample if needed
        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, sr, self.target_sr)

        # Normalise amplitude to avoid huge scale differences between samples
        wav = wav / (wav.abs().max() + 1e-8)

        # Mel -> dB -> normalisation
        mel = self.melspec(wav)
        mel = self.db(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-8)
        return mel.squeeze(0)


def pad_or_crop_mel(mel: torch.Tensor, t_fixed: int) -> torch.Tensor:
    """
    I force the time dimension of mel spectrogram to be fixed (t_fixed).
    This way the audio Transformer can have a fixed positional embedding length.
    """
    n_mels, T = mel.shape
    if T == t_fixed:
        return mel
    if T > t_fixed:
        return mel[:, :t_fixed]
    pad = torch.zeros(n_mels, t_fixed - T, dtype=mel.dtype)
    return torch.cat([mel, pad], dim=1)


# -----------------------------
# Dataset (Audio + Video)
# -----------------------------
class RAVDESS_AV_Dataset(Dataset):
    """
    This dataset returns:
    - frames: [n_frames, 3, H, W]
    - mel:    [n_mels, T_fixed]
    - label:  integer class
    - actor:  integer actor id (useful for debugging)
    """
    def __init__(
        self,
        files: List[str],
        wav_cache_dir: str,
        n_frames: int = 8,
        img_size: int = 224,
        mel_bins: int = 64,
        mel_t_fixed: int = 600,
        augment: bool = False,
        only_modality: int = 1,
        only_channel: int = 2,
        drop_neutral: bool = True,
    ):
        self.files = []
        self.labels = []
        self.augment = augment

        # I filter files based on modality/channel and selected emotion set.
        # This keeps experiments consistent and prevents accidental data leakage.
        for f in files:
            meta = parse_ravdess_filename(f)

            if only_modality is not None and meta["modality"] != only_modality:
                continue
            if only_channel is not None and meta["channel"] != only_channel:
                continue

            emo_name = EMOTION_ID_TO_NAME[meta["emotion"]]

            if drop_neutral and emo_name == "neutral":
                continue
            if emo_name not in ACTIVE_EMOTIONS:
                continue

            self.files.append(f)
            self.labels.append(EMO_TO_IDX[emo_name])

        self.wav_cache_dir = wav_cache_dir
        self.n_frames = n_frames
        self.mel_t_fixed = mel_t_fixed
        self.audio_pre = AudioPreproc(target_sr=16000, n_mels=mel_bins)

        # Video preprocessing:
        # I used standard ImageNet normalisation because ViT pretrained weights expect it.
        base = [
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]

        # When augment=True (training), I apply mild spatial/color augmentation.
        # I kept it mild because facial emotion cues can be subtle, and too strong
        # augmentation can destroy them.
        if augment:
            aug = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.10, hue=0.04),
            ]
            self.tf = transforms.Compose(aug + base)
        else:
            self.tf = transforms.Compose(base)

        # SpecAugment for audio:
        # I apply it only in training because in evaluation I want clean consistent metrics.
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=60)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=14)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        mp4_path = self.files[idx]
        meta = parse_ravdess_filename(mp4_path)

        y = self.labels[idx]
        actor = meta["actor"]

        # ---- video branch ----
        # Read full video frames and then uniformly sample fixed n_frames.
        frames = load_video_frames_torchvision(mp4_path)
        T = frames.shape[0]
        idxs = uniform_sample_indices(T, self.n_frames)

        # Convert to [T, C, H, W] because torchvision transforms work on [C, H, W].
        frames = frames[idxs].permute(0, 3, 1, 2).contiguous()
        frames = torch.stack([self.tf(f) for f in frames], dim=0)

        # ---- audio branch ----
        # I extract wav from mp4 using cached ffmpeg output.
        wav_path = ensure_wav_from_mp4(mp4_path, self.wav_cache_dir, target_sr=16000)
        wav, sr = torchaudio.load(wav_path)
        wav = wav.squeeze(0)

        # Audio augmentation (train only):
        # I added small random gain and tiny time shift to reduce overfitting.
        # I kept them small because emotion can be sensitive to prosody.
        if self.augment:
            gain = 10 ** (random.uniform(-3.0, 3.0) / 20.0)  # -3dB..+3dB
            wav = wav * gain
            shift = int(random.uniform(-0.05, 0.05) * sr)    # +-50ms
            if shift != 0:
                wav = torch.roll(wav, shifts=shift)

        # Convert waveform -> log-mel features
        mel = self.audio_pre(wav, sr)
        mel = pad_or_crop_mel(mel, self.mel_t_fixed)

        # SpecAugment + noise (train only)
        if self.augment:
            mel = mel + 0.015 * torch.randn_like(mel)
            mel = self.freq_mask(mel)
            mel = self.time_mask(mel)

        return frames, mel, torch.tensor(y, dtype=torch.long), torch.tensor(actor, dtype=torch.long)


# -----------------------------
# Models (Transformer-only)
# -----------------------------
class AudioTransformer(nn.Module):
    """
    Audio encoder:
    I treat mel spectrogram as a sequence over time.
    Each time step is a vector of size n_mels. I project it to d_model,
    add a learnable positional embedding, then run TransformerEncoder layers.
    Finally I do mean pooling over time as a simple global representation.
    """
    def __init__(self, n_mels=64, d_model=256, n_heads=8, n_layers=4, dropout=0.1, max_len=600):
        super().__init__()
        self.proj = nn.Linear(n_mels, d_model)

        # Learnable positional embedding (I used learnable instead of sinusoidal to keep it simple).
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
        # mel: [B, M, T] where M=n_mels
        B, M, T = mel.shape

        # Convert to [B, T, M] so Transformer sees time as sequence dimension.
        x = mel.transpose(1, 2)
        x = self.proj(x)

        # Add positional embeddings (truncate to max_len if needed)
        Tcap = min(T, self.pos.size(1))
        x = x[:, :Tcap, :] + self.pos[:, :Tcap, :]
        x = self.enc(x)
        x = self.norm(x)

        # Mean pooling gives a single vector per sample.
        return x.mean(dim=1)


class ViTTemporalTransformer(nn.Module):
    """
    Video encoder:
    - I used a pretrained ViT (from timm) as a per-frame feature extractor.
    - Then I added a temporal Transformer encoder on top to model motion / dynamics.
    - Finally mean pooling over frames gives a global video embedding.

    I used 'vit_small_patch16_224' because it is a good trade-off between speed and performance.
    """
    def __init__(self, vit_name="vit_small_patch16_224", pretrained=True, n_frames=8,
                 temporal_layers=2, temporal_heads=8, dropout=0.1):
        super().__init__()
        import timm

        self.n_frames = n_frames

        # timm model with num_classes=0 returns features instead of logits.
        self.vit = timm.create_model(vit_name, pretrained=pretrained, num_classes=0)
        d = self.vit.num_features

        # Temporal Transformer encoder:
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

        # Learnable temporal positional embeddings for frame index
        self.pos = nn.Parameter(torch.zeros(1, n_frames, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.out_dim = d

    def forward_features(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: [B, T, C, H, W]
        B, T, C, H, W = frames.shape

        # Flatten time into batch for ViT (frame-level features)
        x = frames.view(B * T, C, H, W)
        feat = self.vit(x)                 # [B*T, d]
        feat = feat.view(B, T, -1)         # [B, T, d]

        # Temporal modelling
        feat = feat + self.pos[:, :T, :]
        feat = self.temporal(feat)

        # Mean pooling across time gives a single embedding per video
        return feat.mean(dim=1)


class AVFusionModel(nn.Module):
    """
    Fusion head:
    I concatenate video embedding and audio embedding, then use:
    LayerNorm + Dropout + Linear classifier.
    I kept the head simple because most representational power is in the backbones.
    """
    def __init__(self, video_model: ViTTemporalTransformer, audio_model: AudioTransformer,
                 audio_dim=256, num_classes=5, dropout=0.25):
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
# Class-Balanced Focal Loss (effective number)
# -----------------------------
class ClassBalancedFocalLoss(nn.Module):
    """
    I used a Class-Balanced Focal Loss because:
    - Plain CE can ignore minority classes.
    - Focal Loss focuses on hard samples.
    - Class-balanced weighting using "effective number of samples" gives a principled alpha.

    beta close to 1 means we smooth the effective number calculation, which helps stability.
    """
    def __init__(self, samples_per_class: List[int], beta: float = 0.999, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

        # effective number weights
        spc = torch.tensor(samples_per_class, dtype=torch.float32)
        effective_num = 1.0 - torch.pow(torch.tensor(beta), spc)
        weights = (1.0 - beta) / (effective_num + 1e-8)

        # Normalising weights keeps the average weight ~ 1, which makes learning rate tuning easier.
        weights = weights / weights.mean()
        self.register_buffer("alpha", weights)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        at = self.alpha[targets]
        loss = at * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


# -----------------------------
# Sampler
# -----------------------------
def make_boosted_sampler_from_labels(labels: List[int], boost_map: Dict[int, float]) -> WeightedRandomSampler:
    """
    I used WeightedRandomSampler to oversample minority/hard classes.
    Additionally, I added a manual boost_map so I can explicitly prioritise sad/fearful
    during training, because in early experiments those classes tend to have lower recall.
    """
    cnt = Counter(labels)
    weights = []
    for y in labels:
        w = 1.0 / max(cnt[y], 1)               # inverse frequency
        w = w * float(boost_map.get(y, 1.0))   # manual boost
        weights.append(w)
    return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


# -----------------------------
# Plots
# -----------------------------
def plot_learning_curves(history: dict, save_path="learning_curves.png"):
    """
    I plot loss curves and validation metrics to make training behaviour interpretable.
    This helps me justify in the report whether overfitting happened, and whether optimisation helps.
    """
    epochs = np.arange(1, len(history["val_loss"]) + 1)

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.plot(epochs, history["val_macro_f1"], label="val_macro_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation Accuracy / Macro-F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig("val_metrics.png", dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path="confusion_matrix.png"):
    """
    Confusion matrix visualisation:
    I used it mainly to inspect which emotions get confused (e.g., sad vs fearful).
    """
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    # I dynamically choose text colour threshold for visibility.
    thresh = cm.max() * 0.6 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            plt.text(j, i, str(val), ha="center", va="center",
                     color="white" if val > thresh else "black")

    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_class_metrics(y_true, y_pred, labels, label_names, save_path="class_metrics.png"):
    """
    I plotted precision/recall/F1 per class because just accuracy is not enough.
    In particular, I watch recall of sad/fearful because those were the weakest previously.
    """
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)

    x = np.arange(len(labels))
    width = 0.25

    plt.figure()
    plt.bar(x - width, p, width, label="Precision")
    plt.bar(x, r, width, label="Recall")
    plt.bar(x + width, f1, width, label="F1")
    plt.xticks(x, label_names, rotation=45, ha="right")
    plt.ylim(0, 1.0)
    plt.title("Per-class metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


# -----------------------------
# Train / Eval
# -----------------------------
@dataclass
class CFG:
    """
    I collected all hyperparameters in one dataclass so that:
    - It is easy to tune values and keep track of experiments.
    - I can save cfg into checkpoint json for reproducibility.
    """
    data_root: str = r"RAVDESS"
    wav_cache: str = r"./_wav_cache"

    # Dataset filtering:
    # channel=2 usually corresponds to video+audio (depending on RAVDESS structure),
    # and modality=1 selection was used for consistency with how we filtered earlier.
    only_channel: int = 2
    only_modality: int = 1
    drop_neutral: bool = True

    # Fixed input sizes:
    n_frames: int = 8
    img_size: int = 224
    mel_bins: int = 64
    mel_t_fixed: int = 600

    # Because of GPU constraints and video ViT memory cost, I used batch_size=1.
    # Then I compensate with gradient accumulation.
    batch_size: int = 1
    grad_accum_steps: int = 8   # effective batch ~ 8 (important!)

    num_workers: int = 0
    epochs: int = 15            # I train longer since I freeze/unfreeze and also use cosine schedule

    # Learning rates:
    # I used smaller LR for pretrained ViT backbone, larger LR for head and other layers.
    lr_head: float = 6e-5
    lr_vit: float = 1e-5
    wd: float = 0.05

    # Video backbone:
    vit_name: str = "vit_small_patch16_224"
    temporal_layers: int = 2
    temporal_heads: int = 8

    # Audio transformer:
    audio_dim: int = 256
    audio_layers: int = 4
    audio_heads: int = 8

    # I freeze ViT for a few epochs to stabilise the head and prevent early catastrophic updates.
    freeze_vit_epochs: int = 3

    # Oversampling boost:
    sampler_boost_sad: float = 3.0
    sampler_boost_fearful: float = 2.5

    # Class-balanced focal params:
    cb_beta: float = 0.999
    focal_gamma: float = 2.0

    # Gradient clipping helps prevent spikes when training with accumulation.
    grad_clip: float = 1.0

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Pre-extracting wav cache saves time.
    preextract_wav_cache: bool = True


@torch.no_grad()
def eval_loop(model, loader, device):
    """
    Evaluation loop:
    I compute:
    - average cross-entropy loss (for reference)
    - accuracy
    - macro-F1 (main metric for checkpointing)
    I also store y_true/y_pred to compute confusion matrix and detailed report afterwards.
    """
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    y_true, y_pred = [], []

    for frames, mel, y, _actor in loader:
        frames = frames.to(device, non_blocking=True)
        mel = mel.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(frames, mel)
        loss = F.cross_entropy(logits, y)

        loss_sum += loss.item() * y.size(0)
        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())

    acc = correct / max(total, 1)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return loss_sum / max(total, 1), acc, macro_f1, y_true, y_pred


def preextract_all_wavs(files: List[str], cfg: CFG):
    """
    I pre-extract wav files to a cache directory once.
    This avoids ffmpeg overhead during training and makes epochs much faster.
    """
    print(">>> Pre-extracting WAV cache (ffmpeg).")
    for f in tqdm(files, desc="WAV cache"):
        _ = ensure_wav_from_mp4(f, cfg.wav_cache, target_sr=16000)
    print(">>> WAV cache ready:", cfg.wav_cache)


def print_label_distribution(labels: List[int], name: str):
    """
    I print label counts per split to verify class balance and check whether sad/fearful
    are underrepresented. This also helps explain results in the report.
    """
    cnt = Counter(labels)
    print(f">>> {name} label counts:")
    for k in range(len(ACTIVE_EMOTIONS)):
        print(f"    {k:2d} ({ACTIVE_EMOTIONS[k]}): {cnt.get(k, 0)}")


def train():
    """
    Main training function:
    - prepares dataset split
    - builds dataloaders
    - initialises models
    - trains with AMP + gradient accumulation + CB focal loss
    - saves the best checkpoint by validation macro-F1
    - evaluates on test set and saves reports/plots
    """
    cfg = CFG()
    set_seed(cfg.seed)

    # GPU config:
    # I turned on TF32 and cudnn benchmark because it usually speeds up training.
    if cfg.device == "cuda":
        print(">>> Using GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        print(">>> Using CPU (cuda not available).")

    files = list_ravdess_mp4(cfg.data_root)
    if not files:
        raise RuntimeError(f"No RAVDESS mp4 found under {cfg.data_root}.")

    # Audio cache extraction
    if cfg.preextract_wav_cache:
        preextract_all_wavs(files, cfg)

    # Actor-independent split
    tr_files, va_files, te_files = actor_disjoint_split(files, seed=cfg.seed)

    # Datasets
    ds_tr = RAVDESS_AV_Dataset(
        tr_files, cfg.wav_cache,
        n_frames=cfg.n_frames, img_size=cfg.img_size,
        mel_bins=cfg.mel_bins, mel_t_fixed=cfg.mel_t_fixed,
        augment=True, only_modality=cfg.only_modality, only_channel=cfg.only_channel,
        drop_neutral=cfg.drop_neutral
    )
    ds_va = RAVDESS_AV_Dataset(
        va_files, cfg.wav_cache,
        n_frames=cfg.n_frames, img_size=cfg.img_size,
        mel_bins=cfg.mel_bins, mel_t_fixed=cfg.mel_t_fixed,
        augment=False, only_modality=cfg.only_modality, only_channel=cfg.only_channel,
        drop_neutral=cfg.drop_neutral
    )
    ds_te = RAVDESS_AV_Dataset(
        te_files, cfg.wav_cache,
        n_frames=cfg.n_frames, img_size=cfg.img_size,
        mel_bins=cfg.mel_bins, mel_t_fixed=cfg.mel_t_fixed,
        augment=False, only_modality=cfg.only_modality, only_channel=cfg.only_channel,
        drop_neutral=cfg.drop_neutral
    )

    print(">>> Split sizes:", len(ds_tr), len(ds_va), len(ds_te))
    print_label_distribution(ds_tr.labels, "TRAIN")
    print_label_distribution(ds_va.labels, "VAL")
    print_label_distribution(ds_te.labels, "TEST")

    # Oversampling: I boost sad/fearful to force the model to see them more frequently.
    boost_map = {
        EMO_TO_IDX["sad"]: cfg.sampler_boost_sad,
        EMO_TO_IDX["fearful"]: cfg.sampler_boost_fearful,
    }
    sampler = make_boosted_sampler_from_labels(ds_tr.labels, boost_map)

    # DataLoaders
    # pin_memory helps speed for GPU transfers, but not necessary on CPU.
    dl_tr = DataLoader(
        ds_tr, batch_size=cfg.batch_size, sampler=sampler,
        num_workers=cfg.num_workers, pin_memory=(cfg.device == "cuda")
    )
    dl_va = DataLoader(
        ds_va, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=(cfg.device == "cuda")
    )
    dl_te = DataLoader(
        ds_te, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=(cfg.device == "cuda")
    )

    # Models
    video = ViTTemporalTransformer(
        vit_name=cfg.vit_name, pretrained=True, n_frames=cfg.n_frames,
        temporal_layers=cfg.temporal_layers, temporal_heads=cfg.temporal_heads
    )
    audio = AudioTransformer(
        n_mels=cfg.mel_bins, d_model=cfg.audio_dim,
        n_heads=cfg.audio_heads, n_layers=cfg.audio_layers,
        max_len=cfg.mel_t_fixed
    )
    model = AVFusionModel(video, audio, audio_dim=cfg.audio_dim, num_classes=len(ACTIVE_EMOTIONS)).to(cfg.device)

    # Class-balanced focal loss uses counts from training set
    train_counts = [Counter(ds_tr.labels).get(i, 0) for i in range(len(ACTIVE_EMOTIONS))]
    print(">>> Train counts:", dict(zip(ACTIVE_EMOTIONS, train_counts)))
    cb_focal = ClassBalancedFocalLoss(train_counts, beta=cfg.cb_beta, gamma=cfg.focal_gamma).to(cfg.device)
    print(">>> CB-Focal alpha:", cb_focal.alpha.detach().cpu().numpy().round(3).tolist())

    # Parameter groups:
    # - ViT backbone: smaller LR
    # - everything else: larger LR
    vit_params = list(model.video.vit.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("video.vit.")]

    opt = torch.optim.AdamW(
        [{"params": vit_params, "lr": cfg.lr_vit},
         {"params": other_params, "lr": cfg.lr_head}],
        weight_decay=cfg.wd
    )

    # Scheduler:
    # I used cosine annealing because it often works well for transformer fine-tuning.
    # Since we step scheduler per "optimizer update" (after grad accumulation),
    # I scaled total_steps accordingly.
    total_steps = cfg.epochs * max(len(dl_tr), 1) // max(cfg.grad_accum_steps, 1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))

    # AMP scaler:
    # Mixed precision reduces memory usage and speeds up training on GPU.
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.device == "cuda"))

    best_macro_f1 = -1.0
    best_path = "best_av_transformer.pt"
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    # Freeze ViT for first few epochs:
    # I did this because the head starts random, and freezing backbone avoids
    # damaging pretrained weights too early.
    if cfg.freeze_vit_epochs > 0:
        for p in model.video.vit.parameters():
            p.requires_grad = False
        print(f">>> Froze ViT for first {cfg.freeze_vit_epochs} epochs.")

    for ep in range(1, cfg.epochs + 1):
        # Unfreeze after freeze period
        if cfg.freeze_vit_epochs > 0 and ep == cfg.freeze_vit_epochs + 1:
            for p in model.video.vit.parameters():
                p.requires_grad = True
            print(">>> Unfreezing ViT backbone now.")

        model.train()
        pbar = tqdm(dl_tr, desc=f"Epoch {ep}/{cfg.epochs}")

        train_loss_sum = 0.0
        train_n = 0
        opt.zero_grad(set_to_none=True)

        # I track accumulation steps manually
        step_in_accum = 0

        for frames, mel, y, _actor in pbar:
            frames = frames.to(cfg.device, non_blocking=True)
            mel = mel.to(cfg.device, non_blocking=True)
            y = y.to(cfg.device, non_blocking=True)

            # autocast enables mixed precision
            with torch.amp.autocast(device_type="cuda", enabled=(cfg.device == "cuda")):
                logits = model(frames, mel)
                loss = cb_focal(logits, y)

                # divide loss so that the effective gradient magnitude stays consistent
                loss = loss / max(cfg.grad_accum_steps, 1)

            scaler.scale(loss).backward()

            # For logging I multiply back to show the "real" loss scale
            train_loss_sum += float(loss.item()) * y.size(0) * max(cfg.grad_accum_steps, 1)
            train_n += y.size(0)

            step_in_accum += 1
            if step_in_accum >= cfg.grad_accum_steps:
                # Before stepping, I unscale gradients and clip them
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

                # Scheduler step after optimizer step
                sch.step()
                step_in_accum = 0

            pbar.set_postfix(loss=float(loss.item()) * max(cfg.grad_accum_steps, 1),
                             lr=float(opt.param_groups[0]["lr"]))

        # If the number of batches is not divisible by grad_accum_steps,
        # I flush remaining grads at the end of the epoch.
        if step_in_accum > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sch.step()

        tr_loss = train_loss_sum / max(train_n, 1)
        va_loss, va_acc, va_macro_f1, _, _ = eval_loop(model, dl_va, cfg.device)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_macro_f1"].append(va_macro_f1)

        print(f"[Epoch {ep}] train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
              f"val_acc={va_acc:.4f} val_macro_f1={va_macro_f1:.4f}")

        # I checkpoint by macro-F1 because I want balanced class performance,
        # not just accuracy dominated by easier classes.
        if va_macro_f1 > best_macro_f1:
            best_macro_f1 = va_macro_f1
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, best_path)
            print(f"  -> saved {best_path} (val_macro_f1={best_macro_f1:.4f})")

    # Load best checkpoint
    ckpt = torch.load(best_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])

    # Final test evaluation
    te_loss, te_acc, te_macro_f1, y_true, y_pred = eval_loop(model, dl_te, cfg.device)
    print(f"\n[TEST] loss={te_loss:.4f} acc={te_acc:.4f} macro_f1={te_macro_f1:.4f}\n")

    labels = list(range(len(ACTIVE_EMOTIONS)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=ACTIVE_EMOTIONS,
        digits=4,
        zero_division=0
    ))

    # Save results to json so I can directly reference them in the report.
    out = {
        "test_loss": te_loss,
        "test_acc": te_acc,
        "test_macro_f1": te_macro_f1,
        "labels": labels,
        "label_names": ACTIVE_EMOTIONS,
        "confusion_matrix": cm.tolist(),
        "history": history,
        "cfg": cfg.__dict__
    }
    with open("test_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Save plots (learning curves + confusion matrix + per-class metrics)
    plot_learning_curves(history, save_path="learning_curves.png")
    plot_confusion_matrix(cm, ACTIVE_EMOTIONS, save_path="confusion_matrix.png")
    plot_class_metrics(y_true, y_pred, labels, ACTIVE_EMOTIONS, save_path="class_metrics.png")

    print("\nSaved: test_report.json")
    print("Saved: learning_curves.png, val_metrics.png, confusion_matrix.png, class_metrics.png")
    print("\nDone.")


if __name__ == "__main__":
    # I keep cudnn benchmark on for speed, and I clear cuda cache before training
    # to reduce the chance of OOM in back-to-back runs.
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train()
