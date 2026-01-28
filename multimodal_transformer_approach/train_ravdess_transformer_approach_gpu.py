# ============================================================
# CE903 - RAVDESS Audio+Video Emotion Recognition (Transformer-only)
# - I decided to DROP "neutral" because it is too close to calm and also very low count.
# - I added a simple focal loss so the model focuses more on hard classes (sad / fearful).
# - I used different learning rates (small LR for ViT, bigger LR for my heads).
# - I froze ViT a bit longer because unfreezing too early was killing my validation.
# ============================================================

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
from torch.utils.data import Dataset, DataLoader

import torchaudio
import torchvision
from torchvision import transforms
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support


# -----------------------------
# RAVDESS filename parsing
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

# I am using song-only (channel=2) so I only care about these emotions for my experiment.
# I also decided to drop neutral to make the task cleaner (neutral ~ calm).
ACTIVE_EMOTIONS = ["calm", "happy", "sad", "angry", "fearful"]   # 5-class setup
EMO_TO_IDX = {e: i for i, e in enumerate(ACTIVE_EMOTIONS)}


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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def actor_disjoint_split(files: List[str], seed: int = 42, train_ratio=0.70, val_ratio=0.15):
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
    frames, _, _ = torchvision.io.read_video(path, pts_unit="sec")
    return frames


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

    cmd = [
        "ffmpeg", "-y",
        "-i", mp4_path,
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-loglevel", "error",
        wav_path
    ]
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
            power=2.0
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
        return mel.squeeze(0)


def pad_or_crop_mel(mel: torch.Tensor, t_fixed: int) -> torch.Tensor:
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
        only_channel: int = None,
        drop_neutral: bool = True,
    ):
        self.files = []
        self.drop_neutral = drop_neutral

        for f in files:
            meta = parse_ravdess_filename(f)

            if only_modality is not None and meta["modality"] != only_modality:
                continue
            if only_channel is not None and meta["channel"] != only_channel:
                continue

            emo_name = EMOTION_ID_TO_NAME[meta["emotion"]]

            # I drop neutral on purpose (neutral~calm and it is low count).
            if self.drop_neutral and emo_name == "neutral":
                continue

            # I also keep only the active emotions for this run.
            if emo_name not in ACTIVE_EMOTIONS:
                continue

            self.files.append(f)

        self.wav_cache_dir = wav_cache_dir
        self.n_frames = n_frames
        self.mel_t_fixed = mel_t_fixed

        self.audio_pre = AudioPreproc(target_sr=16000, n_mels=mel_bins)

        base = [
            transforms.Resize((img_size, img_size), antialias=True),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225)),
        ]

        if augment:
            aug = [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1,
                                       saturation=0.05, hue=0.02),
            ]
            self.tf = transforms.Compose(aug + base)
        else:
            self.tf = transforms.Compose(base)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        mp4_path = self.files[idx]
        meta = parse_ravdess_filename(mp4_path)

        emo_name = EMOTION_ID_TO_NAME[meta["emotion"]]
        y = EMO_TO_IDX[emo_name]
        actor = meta["actor"]

        frames = load_video_frames_torchvision(mp4_path)
        T = frames.shape[0]
        idxs = uniform_sample_indices(T, self.n_frames)

        frames = frames[idxs].permute(0, 3, 1, 2).contiguous()
        frames = torch.stack([self.tf(f) for f in frames], dim=0)

        wav_path = ensure_wav_from_mp4(mp4_path, self.wav_cache_dir, target_sr=16000)
        wav, sr = torchaudio.load(wav_path)
        wav = wav.squeeze(0)

        mel = self.audio_pre(wav, sr)
        mel = pad_or_crop_mel(mel, self.mel_t_fixed)

        return frames, mel, torch.tensor(y, dtype=torch.long), torch.tensor(actor, dtype=torch.long)


# -----------------------------
# Models (Transformer-only)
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
            norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        B, M, T = mel.shape
        x = mel.transpose(1, 2)
        x = self.proj(x)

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
            norm_first=True
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=temporal_layers)

        self.pos = nn.Parameter(torch.zeros(1, n_frames, d))
        nn.init.trunc_normal_(self.pos, std=0.02)

        self.out_dim = d

    def forward_features(self, frames: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = frames.shape
        x = frames.view(B * T, C, H, W)
        feat = self.vit(x)
        feat = feat.view(B, T, -1)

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
            nn.Linear(vdim + audio_dim, num_classes)
        )

    def forward(self, frames: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        v = self.video.forward_features(frames)
        a = self.audio(mel)
        x = torch.cat([v, a], dim=1)
        return self.head(x)


# -----------------------------
# Focal Loss (simple)
# -----------------------------
def focal_loss(logits: torch.Tensor, targets: torch.Tensor, weight=None, gamma: float = 1.5):
    # I used focal loss because my model was too confident on easy classes (happy/angry).
    # This forces it to care more about the difficult mistakes (sad/fearful).
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
    pt = torch.exp(-ce)
    loss = ((1.0 - pt) ** gamma) * ce
    return loss.mean()


# -----------------------------
# Plots
# -----------------------------
def plot_learning_curves(history: dict, save_path="learning_curves.png"):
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
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig("val_accuracy.png", dpi=200)
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list, save_path="confusion_matrix.png"):
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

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
    data_root: str = r"RAVDESS"
    wav_cache: str = r"./_wav_cache"

    only_channel: int = 2
    only_modality: int = 1

    drop_neutral: bool = True

    n_frames: int = 8
    img_size: int = 224
    mel_bins: int = 64
    mel_t_fixed: int = 600

    batch_size: int = 1
    num_workers: int = 0

    epochs: int = 12

    # I keep head/audio LR higher, and ViT LR smaller.
    lr_head: float = 5e-5
    lr_vit: float = 1e-5
    wd: float = 0.05

    vit_name: str = "vit_small_patch16_224"
    temporal_layers: int = 2
    temporal_heads: int = 8

    audio_dim: int = 256
    audio_layers: int = 4
    audio_heads: int = 8

    # I unfreeze later because early unfreeze was destroying validation.
    freeze_vit_epochs: int = 4

    focal_gamma: float = 1.5

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    preextract_wav_cache: bool = True
    grad_clip: float = 1.0


@torch.no_grad()
def eval_loop(model, loader, device, class_weights=None):
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    y_true, y_pred = [], []

    for frames, mel, y, _actor in loader:
        frames = frames.to(device, non_blocking=True)
        mel = mel.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(frames, mel)
        loss = F.cross_entropy(logits, y, weight=class_weights)

        loss_sum += loss.item() * y.size(0)
        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())

    acc = correct / max(total, 1)
    return loss_sum / max(total, 1), acc, y_true, y_pred


def preextract_all_wavs(files: List[str], cfg: CFG):
    print(">>> I am pre-extracting WAV cache (ffmpeg).")
    for f in tqdm(files, desc="WAV cache"):
        _ = ensure_wav_from_mp4(f, cfg.wav_cache, target_sr=16000)
    print(">>> WAV cache ready:", cfg.wav_cache)


def compute_class_weights(ds: Dataset, num_classes: int, device: str) -> torch.Tensor:
    cnt = Counter()
    for i in range(len(ds)):
        _, _, y, _ = ds[i]
        cnt[int(y)] += 1

    weights = torch.ones(num_classes, dtype=torch.float32)
    for k in range(num_classes):
        weights[k] = 1.0 / max(cnt.get(k, 0), 1)

    weights = weights / weights.mean()
    return weights.to(device)


def print_label_distribution(ds: Dataset, name: str):
    cnt = Counter()
    for i in range(len(ds)):
        _, _, y, _ = ds[i]
        cnt[int(y)] += 1

    print(f">>> {name} label counts:")
    for k in sorted(cnt.keys()):
        print(f"    {k:2d} ({ACTIVE_EMOTIONS[k]}): {cnt[k]}")


def train():
    cfg = CFG()
    set_seed(cfg.seed)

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

    if cfg.preextract_wav_cache:
        preextract_all_wavs(files, cfg)

    tr_files, va_files, te_files = actor_disjoint_split(files, seed=cfg.seed)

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
    if len(ds_tr) == 0:
        raise RuntimeError("Train set is empty after filters. Check channel/modality.")

    print_label_distribution(ds_tr, "TRAIN")
    print_label_distribution(ds_va, "VAL")
    print_label_distribution(ds_te, "TEST")

    dl_tr = DataLoader(
        ds_tr, batch_size=cfg.batch_size, shuffle=True,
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

    class_weights = compute_class_weights(ds_tr, num_classes=len(ACTIVE_EMOTIONS), device=cfg.device)
    print(">>> class_weights:", class_weights.detach().cpu().numpy().round(3).tolist())

    # I set different LR: small for ViT, bigger for my fusion/head and audio transformer.
    vit_params = list(model.video.vit.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("video.vit.")]

    opt = torch.optim.AdamW(
        [
            {"params": vit_params, "lr": cfg.lr_vit},
            {"params": other_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.wd
    )

    total_steps = cfg.epochs * max(len(dl_tr), 1)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.device == "cuda"))

    best_va = -1.0
    best_path = "best_av_transformer.pt"
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    # I freeze ViT first to stabilize training.
    if cfg.freeze_vit_epochs > 0:
        for p in model.video.vit.parameters():
            p.requires_grad = False
        print(f">>> I froze ViT for the first {cfg.freeze_vit_epochs} epochs.")

    for ep in range(1, cfg.epochs + 1):
        if cfg.freeze_vit_epochs > 0 and ep == cfg.freeze_vit_epochs + 1:
            for p in model.video.vit.parameters():
                p.requires_grad = True
            print(">>> I am unfreezing ViT backbone now.")

        model.train()
        pbar = tqdm(dl_tr, desc=f"Epoch {ep}/{cfg.epochs}")

        train_loss_sum = 0.0
        train_n = 0

        for frames, mel, y, _actor in pbar:
            frames = frames.to(cfg.device, non_blocking=True)
            mel = mel.to(cfg.device, non_blocking=True)
            y = y.to(cfg.device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=(cfg.device == "cuda")):
                logits = model(frames, mel)
                loss = focal_loss(logits, y, weight=class_weights, gamma=cfg.focal_gamma)

            scaler.scale(loss).backward()

            # I added gradient clipping because batch=1 can be unstable sometimes.
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            scaler.step(opt)
            scaler.update()
            sch.step()

            train_loss_sum += loss.item() * y.size(0)
            train_n += y.size(0)

            pbar.set_postfix(loss=float(loss.item()), lr=float(opt.param_groups[0]["lr"]))

        tr_loss = train_loss_sum / max(train_n, 1)
        va_loss, va_acc, _, _ = eval_loop(model, dl_va, cfg.device, class_weights=class_weights)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        print(f"[Epoch {ep}] train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f}")

        if va_acc > best_va:
            best_va = va_acc
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, best_path)
            print(f"  -> saved {best_path} (val_acc={best_va:.4f})")

    ckpt = torch.load(best_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])

    te_loss, te_acc, y_true, y_pred = eval_loop(model, dl_te, cfg.device, class_weights=class_weights)
    print(f"\n[TEST] loss={te_loss:.4f} acc={te_acc:.4f}\n")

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

    out = {
        "test_loss": te_loss,
        "test_acc": te_acc,
        "labels": labels,
        "label_names": ACTIVE_EMOTIONS,
        "confusion_matrix": cm.tolist(),
        "history": history,
        "cfg": cfg.__dict__
    }
    with open("test_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    plot_learning_curves(history, save_path="learning_curves.png")
    plot_confusion_matrix(cm, ACTIVE_EMOTIONS, save_path="confusion_matrix.png")
    plot_class_metrics(y_true, y_pred, labels, ACTIVE_EMOTIONS, save_path="class_metrics.png")

    print("\nSaved: test_report.json")
    print("Saved: learning_curves.png, val_accuracy.png, confusion_matrix.png, class_metrics.png")
    print("\nDone.")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    train()
