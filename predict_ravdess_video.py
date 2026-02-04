# predict_ravdess_video.py
# Inference-only script for RAVDESS Video_Song mp4

import torch
import torch.nn.functional as F
import torchaudio
from torchvision.io import read_video
from torchvision import transforms

from train_ravdess_av import Cfg, AVNet, CLASS_NAMES, NUM_CLASSES


@torch.no_grad()
def predict_video(model, video_path, cfg, device):
    model.eval()

    v, a, info = read_video(video_path, pts_unit="sec")

    # -------- audio --------
    audio = a
    sr = info.get("audio_fps", 48000)

    if audio.ndim == 2:
        if audio.shape[0] <= 8 and audio.shape[1] > audio.shape[0]:
            audio = audio.mean(dim=0)
        else:
            audio = audio.mean(dim=1)

    if sr and int(sr) != cfg.sample_rate:
        audio = torchaudio.functional.resample(audio, int(sr), cfg.sample_rate)

    target_len = int(cfg.sample_rate * cfg.audio_sec)
    audio = audio[:target_len]
    if audio.numel() < target_len:
        audio = F.pad(audio, (0, target_len - audio.numel()))

    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_mels=cfg.n_mels,
        n_fft=1024,
        hop_length=320,
        win_length=1024,
    )(audio)

    mel = torch.log(mel.clamp_min(1e-6))
    mel = mel.transpose(0, 1).unsqueeze(0).to(device)
    pad = torch.zeros(1, mel.shape[1], dtype=torch.bool).to(device)

    # -------- video --------
    Tv = v.shape[0]
    idx = torch.linspace(0, Tv - 1, steps=cfg.frames).long()
    frames = v[idx].permute(0, 3, 1, 2)

    vtfm = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    frames = vtfm(frames)
    frames = frames.unsqueeze(0).to(device)

    # -------- predict --------
    logits, _ = model(mel, pad, frames)
    probs = torch.softmax(logits, dim=1)[0]

    pred = probs.argmax().item()
    return CLASS_NAMES[pred], probs[pred].item(), probs.cpu().numpy()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = Cfg(
        root="Path",
        subset="Video_Song_Actor_*",
        frames=4,
        img_size=96,
    )

    model = AVNet(n_mels=cfg.n_mels, d=256, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load("best_model_song.pt", map_location=device))
    model.eval()

    video_path = "RAVDESS/Video_Song_Actor_11/Actor_11/01-02-03-02-01-01-11.mp4"

    emotion, confidence, probs = predict_video(model, video_path, cfg, device)

    print("\n=== INFERENCE ONLY ===")
    print("Video:", video_path)
    print("Predicted emotion:", emotion)
    print("Confidence:", round(confidence, 3))
    print("Probabilities:", probs)
