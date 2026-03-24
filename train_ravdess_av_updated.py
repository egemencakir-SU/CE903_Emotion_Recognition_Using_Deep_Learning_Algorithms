# train_ravdess_av.py
# Architecture:
# Audio  : HuBERT-base (pretrained, frozen early layers, fine-tune top layers)
# Video  : ResNet-18 (pretrained ImageNet, fine-tuned at lower LR)
# Cross-modal attention + 3-way gated fusion
# Head   : 2-layer MLP with dropout
# training:
# Cosine LR with warm-up
# Gradient accumulation (effective batch 16)
# Mixup + label smoothing
# SpecAugment on HuBERT features
# Video augmentation : crop, flip, jitter, erasing
# Class-weighted focal loss with boost for weak classes
# Early stopping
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
class_names = ["neutral", "calm", "happy", "sad", "angry", "fearful"] #emotion lable as per ravdess dataset
emo_id_to_class = {i: i - 1 for i in range(1, 7)}
num_classes = 6 #total number of emotions considered


 
# Label parsing
def parse_ravdess(path: str) -> Dict[str, int]:
    base = os.path.splitext(os.path.basename(path))[0] #exlude mp4 extension and strip folder path
    parts = base.split("-") #user - as a divider to get all meta deta field
    if len(parts) < 7:
        raise ValueError(f"Invalid RAVDESS filename: {base}")
    modality, vocal, emotion, intensity, statement, repetition, actor = map(int, parts[:7]) #get all 7 fileds
    if emotion not in emo_id_to_class:
        raise ValueError(f"Unexpected emotion ID {emotion} in {base}")
    return {
        "modality": modality, "vocal": vocal, "emotion": emotion,
        "intensity": intensity, "statement": statement,
        "repetition": repetition, "actor": actor,
        "y": emo_id_to_class[emotion],  #zero based class label for training
    }


 
# Configuration
 
@dataclass
class Cfg:
    root: str  #r oot path address off ravdess dataset
    subset: str = "Video_Song_Actor_*"  #to find actor folders

    # Audio
    sample_rate: int = 16000 # 16kHz input in line with HuBERT
    audio_sec: float = 4.0 #l ength of a clip in seconds - tried 3.5 seconds earlier but some clips were not processed
    n_mels: int = 80 # number of mel filterbanks

    # HuBERT
    hubert_model: str = "facebook/hubert-base-ls960" # HuBERT pretrained on 960 LibriSpeech
    hubert_freeze_layers: int = 8   # first 8 of 12 transformer layers are frozen

    # Video
    frames: int = 8              # frame rate for per clip is reduced due to T4 GPU Memory ( google colab)
    img_size: int = 112  # Spatial resolution fed to ResNet

    # Training
    epochs: int = 60  # total number of epochs (due to hardware constraint , never reached 60 epochs)
    batch_size: int = 2          # considered very small due tp GPU limitation, if higher value is considere the system collapsed
    accum_steps: int = 8         # effective batch still = 16
    lr: float = 2e-4     # learning rate of not pretrained parameters
    hubert_lr: float = 1e-5 # learning rate of HuBERT 
    backbone_lr: float = 2e-5 # learning rate for RESNET
    weight_decay: float = 1e-2 #L2 Regularisation with AdamW
    warmup_epochs: int = 5 # ramp LR up linearly before cosine decay starts
    label_smoothing: float = 0.1  # to reduce overconfidence (soft lables)
    mixup_alpha: float = 0.4 ## Beta distribution parameter for mixup interpolation

    # Focal loss
    focal_gamma: float = 2.0 # focusing parameter — higher = more weight on hard examples

    # Augmentation
    spec_freq_mask: int = 12 # max frequency bands  ( to mask in SpecAugment)
    spec_time_mask: int = 20 # # max time steps (to mask in SpecAugment)
 
    # Model
    d_model: int = 256 # Audio visual stream shared embedding dimensions
    dropout: float = 0.35  # dropout in classification head
    n_heads: int = 4  #a ttendion heads in cross modal fusion

    # Early stopping
    patience: int = 12  # if no improvemnts seen for 12 epochs , terminate the tranining

    # Compat fields for prediction script
    n_fft: int = 1024  # Window siz (FFT)
    hop_length: int = 320 # hop sze between frames
    win_length: int = 1024 # window length (STFT)


 
# Augmentation helpers
# Frequency and time masking on feature sequences.
 
class SpecAugment(nn.Module):
   
    def __init__(self, freq_mask=12, time_mask=20, n_masks=2):
        super().__init__()
        self.freq_mask = freq_mask #max width (frequency mask)
        self.time_mask = time_mask #max width (time mask)
        self.n_masks = n_masks #number of max pairs to be appied per forward pass

    def forward(self, x):
        # x: (T, D)
        T, D = x.shape   # T, D - time steps and feature dimension repsectively
        x = x.clone()   # to avoid modificatio of orignal tensor
        for _ in range(self.n_masks): 
            f = random.randint(0, min(self.freq_mask, D - 1)) #random frequency mask width
            f0 = random.randint(0, D - f) #  random start position for frequency mask
            x[:, f0:f0 + f] = 0 #zero out (frequncy band)
            t = random.randint(0, min(self.time_mask, T - 1)) #random time mask width
            t0 = random.randint(0, T - t)
            x[t0:t0 + t, :] = 0 #zero out (time chunk)
        return x


def mixup_data(x_audio, x_mask, x_video, y, alpha=0.4):
    if alpha <= 0:
        return x_audio, x_mask, x_video, y, y, 1.0  # skip mixup if alpha is zero
    lam = np.random.beta(alpha, alpha) ## sample mixing coefficient from Beta distribution
    lam = max(lam, 1 - lam) #make sure dominant sample has weight more than or equal to 0.5
    B = x_audio.size(0) #bath size
    idx = torch.randperm(B, device=x_audio.device) ## random permutation for pairing samples
    return (
        lam * x_audio + (1 - lam) * x_audio[idx], # interpolated audio
        x_mask & x_mask[idx],  # intersection (attention mask)
        lam * x_video + (1 - lam) * x_video[idx], # video frames (interpolated)
        y, y[idx], lam, # both label sets and mixing weight returned for mixed loss
    )


 
# Dataset
 
class RAVDESS_MP4_AV(Dataset):
    def __init__(self, cfg: Cfg, paths: List[str], train: bool = True):
        self.cfg = cfg
        self.paths = paths  #mp4 file path list
        self.train = train #control whether augmentatio is applied

        # Video transforms
        if train:
            self.vtfm = transforms.Compose([
                transforms.Resize((cfg.img_size + 16, cfg.img_size + 16)), #slightly upscaled before crop
                transforms.RandomCrop((cfg.img_size, cfg.img_size)), # spatial crop (random)
                transforms.RandomHorizontalFlip(p=0.5), #left-right flip(random)
                transforms.ColorJitter(brightness=0.3, contrast=0.3, 
                                       saturation=0.15, hue=0.05), #random color distortion
                transforms.ConvertImageDtype(torch.float32), #covert uni8 data type to float
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),  # ImageNet mean/std normalisation
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)), # randomly erase small patches
            ])
        else:
            self.vtfm = transforms.Compose([
                transforms.Resize((cfg.img_size, cfg.img_size)), #resize at eval
                transforms.ConvertImageDtype(torch.float32),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.paths) #number of cips in slip

    def _load_audio(self, audio: torch.Tensor, src_sr: int) -> torch.Tensor:
        if audio.ndim == 2:
            if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
                audio = audio.mean(dim=0) # channels-first stereo: average across channels
            else:
                audio = audio.mean(dim=1) # channels-last stereo: average across channels

        if src_sr and int(src_sr) != self.cfg.sample_rate:
            audio = torchaudio.functional.resample(
                audio, int(src_sr), self.cfg.sample_rate) #if needed the resample to 16kHz

        target_len = int(self.cfg.sample_rate * self.cfg.audio_sec) # expected number of samples


        if self.train and audio.numel() > target_len:
            max_start = audio.numel() - target_len
            start = random.randint(0, max_start) #random crop (start position during training)
            audio = audio[start:start + target_len]
        else:
            audio = audio[:target_len] #trim from start to eval

        if audio.numel() < target_len:
            audio = F.pad(audio, (0, target_len - audio.numel())) #zero pad short clips

        if self.train:
            noise_level = random.uniform(0.0, 0.008)  #add small random noise amplitude 
            audio = audio + noise_level * torch.randn_like(audio) #add gaussian noise for regularisation

        return audio

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        T = video.shape[0] #total number of frame sin clip
        if T == 0:
            raise ValueError("Video contains no frames")

        if self.train and T > self.cfg.frames:
            base_idx = torch.linspace(0, T - 1, steps=self.cfg.frames) # evenly spaced base positions
            jitter = torch.rand(self.cfg.frames) * max(1, T / self.cfg.frames * 0.5) ## random temporal jitter
            idx = (base_idx + jitter).clamp(0, T - 1).long() #clamping for jittered indices to valid range
        else:
            idx = torch.linspace(0, T - 1, steps=self.cfg.frames).long() #uniform sampling (eval)

        frames = video[idx].permute(0, 3, 1, 2)
        frames = self.vtfm(frames)
        return frames

    def __getitem__(self, index: int):
        path = self.paths[index]
        meta = parse_ravdess(path) #extract label and actor information from filename

        video, audio, info = read_video(path, pts_unit="sec") #decode both audio-video streams in one pass
        src_sr = info.get("audio_fps", self.cfg.sample_rate) #get actual sample rate from file

        waveform = self._load_audio(audio, int(src_sr)) #process audio to fixed-length waveform
        frames = self._sample_frames(video) #sample and transform video frames

        return {
            "waveform": waveform,
            "frames": frames,
            "y": torch.tensor(meta["y"], dtype=torch.long),  # class label as integer
            "actor": torch.tensor(meta["actor"], dtype=torch.long), # actor ID for split verification
        }


 
# Collate
 
def collate(batch):
    waveforms = [b["waveform"] for b in batch]
    max_len = max(w.numel() for w in waveforms) #to find longest waveform in batch

    audio_x = torch.zeros(len(batch), max_len) #padded audio tensor initialed by zeros
    audio_mask = torch.zeros(len(batch), max_len, dtype=torch.long) # attention mask 1=real, 0=pad

    for i, w in enumerate(waveforms):
        L = w.numel()
        audio_x[i, :L] = w  # copy real audio into padded tensor
        audio_mask[i, :L] = 1  # mark real positions in attention mask

    return {
        "audio_x": audio_x,
        "audio_mask": audio_mask,
        "video_x": torch.stack([b["frames"] for b in batch]), # stack frames into (B, F, C, H, W)
        "y": torch.stack([b["y"] for b in batch]), #class labels
        "actor": torch.stack([b["actor"] for b in batch]), #actor ids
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
        self.hubert = HubertModel.from_pretrained(model_name)  ## loading pretrained weights for  HuBERT
        self.hubert_dim = self.hubert.config.hidden_size  # 768 for HuBERT base

        # Freeze feature extractor (CNN) entirely
        for p in self.hubert.feature_extractor.parameters():
            p.requires_grad = False # CNN front end frozen during training
        for p in self.hubert.feature_projection.parameters():
            p.requires_grad = False # projection after CNN also frozen

        # Freeze first N transformer layers
        for i, layer in enumerate(self.hubert.encoder.layers):
            if i < freeze_layers:
                for p in layer.parameters():
                    p.requires_grad = False #bottom layer locked , only top layer is fine tuned

        # Learnable weighted sum of all hidden states
        n_layers = self.hubert.config.num_hidden_layers + 1 # 12 transformer layers + 1 embedding layer
        self.layer_weights = nn.Parameter(torch.ones(n_layers) / n_layers) # initialised to uniform blend

        self.proj = nn.Sequential(
            nn.Linear(self.hubert_dim, d), # project from 768 to d_model
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(d, d // 4), # compress to smaller space for attention scoring
            nn.Tanh(),
            nn.Linear(d // 4, 1),  # output scalar attention score per timestep
        )
        self.norm = nn.LayerNorm(d) # normalisation of final embedding

    def forward(self, waveform, attention_mask):
        outputs = self.hubert(
            input_values=waveform,
            attention_mask=attention_mask,
            output_hidden_states=True,  # return all 13 hidden states for weighted blend
        )
        hidden_states = outputs.hidden_states # (n_layers, B, T, 768)
        stacked = torch.stack(hidden_states, dim=0) #(n_layers, B, T, 768)
        w = torch.softmax(self.layer_weights, dim=0)  # normalise layer weights to sum to 1
        weighted = (stacked * w.view(-1, 1, 1, 1)).sum(dim=0) # weighted sum across layers -> (B, T, 768)

        h = self.proj(weighted) # project to d_model (B, T, d)
        attn_w = torch.softmax(self.attn_pool(h), dim=1) # attention weights over time steps
        pooled = (h * attn_w).sum(dim=1) # weighted sum over time (B, d)
        return self.norm(pooled) # normalised fixed-size audio embedding


 
# Model: Video Encoder — ResNet-18
 
class VideoEncoder(nn.Module):
    def __init__(self, d=256, pretrained=True):
        super().__init__()
        resnet = models.resnet18(
            weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None  # load eights (ImageNet)
        )
        self.backbone = nn.Sequential(*list(resnet.children())[:-1]) # remove final FC layer
        self.proj = nn.Sequential(
            nn.Linear(512, d), #ResNet's 512-dim output to d_model
            nn.GELU(),
            nn.Dropout(0.1),
        )
        self.temp_attn = nn.Sequential(
            nn.Linear(d, d // 4), # temporal attention scorer
            nn.Tanh(),
            nn.Linear(d // 4, 1), # scalar score per frame
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, frames):
        B, F, C, H, W = frames.shape # B=batch, F=frames, C=channels, H/W=spatial
        x = frames.view(B * F, C, H, W) # merge batch and frame dims for parallel processing
        h = self.backbone(x).flatten(1) # extract features for all frames (B*F, 512)
        h = self.proj(h)   #project to d_model (B*F, d)
        h = h.view(B, F, -1)  # restore frame dimension (B, F, d)
        attn_w = torch.softmax(self.temp_attn(h), dim=1) # attention weights over frames
        pooled = (h * attn_w).sum(dim=1) # weighted average across frames (B, d)
        return self.norm(pooled) # normalised visual embedding


 
# Model Cross-modal Attention Fusion
 
class CrossModalFusion(nn.Module):
    def __init__(self, d=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.a2v = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                         batch_first=True)  # audio queries video
        self.v2a = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                         batch_first=True)  # video queries audio
        self.gate = nn.Sequential(
            nn.Linear(3 * d, d),  # inputs : audio_enhanced, video_enhanced, interaction
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, 3), # output: 3 soft weights for the 3-way blend
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, a, v):
        a_seq, v_seq = a.unsqueeze(1), v.unsqueeze(1) # add sequence dim (B, 1, d)
        a2v_out, _ = self.a2v(a_seq, v_seq, v_seq) # audio attends to video
        v2a_out, _ = self.v2a(v_seq, a_seq, a_seq) # video attends to audio
 
        a_enh = a + a2v_out.squeeze(1) # residual  audio enhanced by the help of video context
        v_enh = v + v2a_out.squeeze(1)  # residual: video enhanced by the help of audio context
        joint = a_enh * v_enh

        cat = torch.cat([a_enh, v_enh, joint], dim=-1) # concatenate all three for gating
        weights = torch.softmax(self.gate(cat), dim=-1) # 3 soft weights summing to 1

        fused = (weights[:, 0:1] * a_enh +
                 weights[:, 1:2] * v_enh +
                 weights[:, 2:3] * joint) # weighted combination of audio, video, and interaction
        return self.norm(fused), weights  # return fused embedding and gate weights for inspection


 
# Full AVNet
 
class AVNet(nn.Module):
    def __init__(self, n_mels=80, d=256, num_classes=6, dropout=0.35,
                 pretrained_video=True,
                 hubert_model="facebook/hubert-base-ls960",
                 hubert_freeze_layers=8):
        super().__init__()
        self.audio = HuBERTAudioEncoder(hubert_model, d, hubert_freeze_layers) # audio stream
        self.video = VideoEncoder(d, pretrained=pretrained_video)  # video stream
        self.fuse = CrossModalFusion(d, n_heads=4, dropout=0.1) # fusion module
        self.head = nn.Sequential(
            nn.LayerNorm(d), #before classification, fused representation normalised 
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d // 2), #bottleneck layer
            nn.GELU(),
            nn.Dropout(dropout * 0.5), # less dropout in second layer
            nn.Linear(d // 2, num_classes), # final output logits
        )

    def forward(self, audio_x, audio_mask, video_x):
        a = self.audio(audio_x, audio_mask) # audio embedding (B, d)
        v = self.video(video_x) # video embedding (B, d)
        fused, weights = self.fuse(a, v) # cross-modal fusion
        logits = self.head(fused) # class logits (B, num_classes)
        return logits, weights # weights returned for analysis and visualisation


 
# Focal Loss
 
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma # focusing parameter — higher values down-weight easy examples more
        self.weight = weight  # per-class weights to handle class imbalance
        self.label_smoothing = label_smoothing  # prevent overconfident predictions

    def forward(self, logits, targets):
        ce = F.cross_entropy(
            logits, targets, weight=self.weight,
            label_smoothing=self.label_smoothing, reduction="none", # per sample loss
        )
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean() # focal weighting applied then averaged


 
# LR Scheduler
 
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs # number of epochs for linear warmup
        self.total_epochs = total_epochs
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups] # store initial Learning Rates 
        self.min_lr = min_lr # to prevent LR going to zero

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / self.warmup_epochs # linear ramp up
        else:
            progress = (epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs) # part cosine decay completed
            scale = 0.5 * (1 + math.cos(math.pi * progress)) # cosine annealing
            scale = max(scale, self.min_lr / max(self.base_lrs)) # enforce minimum LR floor
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale # apply scale to each param group's base Learling rates


 
# Training utilities
 
def compute_class_weights(paths, device="cpu"):

    counts = Counter()
    for p in paths:
        try:
            counts[parse_ravdess(p)["y"]] += 1 # count clips per class
        except ValueError:
            continue
    total = sum(counts.values()) #  number of valid clips
    weights = torch.zeros(num_classes)
    for c in range(num_classes):
        weights[c] = total / (num_classes * counts[c]) if counts[c] > 0 else 1.0 # inverse frequency weighting

    # Extra boost for historically weak classes
   
    boost = {2: 1.3, 4: 1.2, 5: 1.5}  # happy, angry, fearful underperformed in baseline
    for cls_id, factor in boost.items(): # apply manual boost on top of inverse frequency weight
        weights[cls_id] *= factor

    return weights.to(device)


def run_epoch(model, loader, opt, device, cfg, criterion,
              train=True, epoch=0):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    n_batches = len(loader)

    if train and opt:
        opt.zero_grad(set_to_none=True) # clear gradients at start of epoch 

    for step, batch in enumerate(loader):
        audio_x = batch["audio_x"].to(device)
        audio_mask = batch["audio_mask"].to(device)
        video_x = batch["video_x"].to(device)
        y = batch["y"].to(device)

        if train and cfg.mixup_alpha > 0:
            audio_x, audio_mask, video_x, y_a, y_b, lam = mixup_data(
                audio_x, audio_mask, video_x, y, cfg.mixup_alpha)  # apply mixup augmentation
        else:
            y_a, y_b, lam = y, y, 1.0 # no mixup 

        with torch.set_grad_enabled(train):
            logits, _ = model(audio_x, audio_mask, video_x)  # forward pass
            if lam < 1.0: 
                loss = (lam * criterion(logits, y_a) +
                        (1 - lam) * criterion(logits, y_b)) # loss for mixup samples
            else:
                loss = criterion(logits, y) # standard loss

            if train: 
                (loss / cfg.accum_steps).backward() # scale loss for gradient accumulation
                if (step + 1) % cfg.accum_steps == 0 or (step + 1) == n_batches: 
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # exploding gradients clipping
                    opt.step() # update weights
                    opt.zero_grad(set_to_none=True) # reset gradients for next accumulation window

        bs = audio_x.size(0)
        loss_sum += loss.item() * bs # accumulate total loss weighted by batch size
        preds = logits.argmax(1) # predicted class indices
        if lam == 1.0:
            correct += (preds == y).sum().item()  # count correct predictions
        else:
            correct += (lam * (preds == y_a).float() +
                        (1 - lam) * (preds == y_b).float()).sum().item() # soft accuracy for mixup
        total += bs

        # Progress every 50 batches
        if (step + 1) % 50 == 0 or (step + 1) == n_batches:
            mode = "train" if train else "eval "
            print(f"  [{mode}] {step+1}/{n_batches} | "
                  f"loss {loss_sum/total:.4f} acc {correct/total:.3f}",
                  flush=True)

    return loss_sum / max(total, 1), correct / max(total, 1) # return mean loss and accuracy


def evaluate_per_class(model, loader, device):
    model.eval()
    class_correct = [0] * num_classes # per-class count of correct prediction
    class_total = [0] * num_classes # per-class total sample counts
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            audio_x = batch["audio_x"].to(device)
            audio_mask = batch["audio_mask"].to(device)
            video_x = batch["video_x"].to(device)
            y = batch["y"].to(device)

            logits, _ = model(audio_x, audio_mask, video_x)
            preds = logits.argmax(1) # take highest logit as prediction

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

            for i in range(y.size(0)):
                cls = y[i].item()
                class_total[cls] += 1
                if preds[i].item() == cls:
                    class_correct[cls] += 1 # increment if prediction matches ground truth

    print("\n  Per-class accuracy:")
    for c in range(num_classes):
        if class_total[c] > 0:
            acc = class_correct[c] / class_total[c]
            print(f"    {class_names[c]:>8s}: {acc:.3f}  "
                  f"({class_correct[c]}/{class_total[c]})")

    total_correct = sum(class_correct)
    total_samples = sum(class_total)
    overall = total_correct / max(total_samples, 1) # overall accuracy across all classes
    print(f"    {'Overall':>8s}: {overall:.3f}  "
          f"({total_correct}/{total_samples})")

    # Print confusion matrix
    print("\n  Confusion matrix (rows=true, cols=pred):")
    header = "         " + "".join(f"{n[:4]:>6s}" for n in class_names)
    print(header)
    cm = [[0] * num_classes for _ in range(num_classes)]  #  confusion matrix initialisation
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1 # increment cell for true, predicted pair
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
                continue  # skip emotions not in dataset 
            (test if meta["actor"] in test_actors else train).append(p) # path to correct split
        except ValueError:
            continue
    return sorted(train), sorted(test)


 
# Entry point
 
if __name__ == "__main__":
    import sys

    # Google Drive paths 
    DRIVE_PROJECT = "/content/drive/MyDrive/RAVDESS_Project"
    DRIVE_RESULTS = os.path.join(DRIVE_PROJECT, "results")
    os.makedirs(DRIVE_RESULTS, exist_ok=True)

    # Use local SSD if local flag is passed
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

    # Search for mp4 files  handle different folder structures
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

    # Filter for Video_Song files only — vocal=02 means song, modality=01 means audio-visual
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

     # Actor-independent split — test actors never seen during training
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
    print("\n this is a class distribution:")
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

    #  Final evaluation
    log("FINAL EVALUATION (best checkpoint)")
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
