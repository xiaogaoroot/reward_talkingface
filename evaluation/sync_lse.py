import importlib.util
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.fftpack import dct
from scipy.io import wavfile
from scipy.signal import medfilt


def _ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError("ffmpeg not found in PATH and imageio_ffmpeg is unavailable") from exc


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mfcc(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])
    frame_len = int(round(0.025 * sample_rate))
    frame_step = int(round(0.010 * sample_rate))
    signal_len = len(audio)
    num_frames = max(1, int(np.ceil(float(abs(signal_len - frame_len)) / frame_step)) + 1)
    pad_len = (num_frames - 1) * frame_step + frame_len
    padded = np.append(audio, np.zeros(max(0, pad_len - signal_len), dtype=np.float32))
    indices = (
        np.tile(np.arange(frame_len), (num_frames, 1))
        + np.tile(np.arange(num_frames) * frame_step, (frame_len, 1)).T
    )
    frames = padded[indices.astype(np.int32)]
    frames *= np.hamming(frame_len)
    mag = np.absolute(np.fft.rfft(frames, 512))
    pow_spec = (1.0 / 512) * (mag ** 2)
    energy = np.sum(pow_spec, axis=1)
    energy = np.where(energy == 0, np.finfo(float).eps, energy)

    low_mel = _hz_to_mel(np.array([0.0]))[0]
    high_mel = _hz_to_mel(np.array([sample_rate / 2.0]))[0]
    mel_points = np.linspace(low_mel, high_mel, 28)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((512 + 1) * hz_points / sample_rate).astype(int)
    fbank = np.zeros((26, 257))
    for m in range(1, 27):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            fbank[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fbank[m - 1, k] = (right - k) / max(right - center, 1)
    feat = np.dot(pow_spec, fbank.T)
    feat = np.where(feat == 0, np.finfo(float).eps, feat)
    cep = dct(np.log(feat), type=2, axis=1, norm="ortho")[:, :13]
    cep[:, 0] = np.log(energy)
    n = np.arange(13)
    lift = 1 + (22 / 2.0) * np.sin(np.pi * n / 22)
    return (cep * lift).T


def _load_syncnet_model(model_py: Path, weights: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("hallo2_lrm_eval_syncnet_model", model_py)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import SyncNetModel.py from {model_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.S(num_layers_in_fc_layers=1024).to(device)
    state = torch.load(weights, map_location="cpu")
    own_state = model.state_dict()
    for name, param in state.items():
        if name in own_state:
            own_state[name].copy_(param)
    model.eval()
    return model


def _calc_pdist(feat1: torch.Tensor, feat2: torch.Tensor, vshift: int) -> list[torch.Tensor]:
    feat2p = F.pad(feat2, (0, 0, vshift, vshift))
    dists = []
    win_size = vshift * 2 + 1
    for index in range(len(feat1)):
        dists.append(F.pairwise_distance(feat1[[index], :].repeat(win_size, 1), feat2p[index:index + win_size, :]))
    return dists


class SyncNetLSE:
    def __init__(
        self,
        *,
        model_dir: str | Path,
        device: str = "cuda",
        batch_size: int = 20,
        vshift: int = 15,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.batch_size = int(batch_size)
        self.vshift = int(vshift)
        self.model = _load_syncnet_model(
            self.model_dir / "SyncNetModel.py",
            self.model_dir / "syncnet_v2.model",
            self.device,
        )

    def evaluate(self, video_path: str | Path) -> Dict[str, float]:
        tmp_dir = Path(tempfile.mkdtemp(prefix="hallo2_lse_"))
        try:
            wav_path = tmp_dir / "audio.wav"
            subprocess.run(
                [
                    _ffmpeg_exe(),
                    "-loglevel",
                    "error",
                    "-y",
                    "-i",
                    str(video_path),
                    "-async",
                    "1",
                    "-ac",
                    "1",
                    "-vn",
                    "-acodec",
                    "pcm_s16le",
                    "-ar",
                    "16000",
                    str(wav_path),
                ],
                check=True,
            )
            images = []
            cap = cv2.VideoCapture(str(video_path))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                images.append(cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA))
            cap.release()
            if len(images) < 6:
                return {"lse_offset": float("nan"), "lse_confidence": float("nan"), "lse_distance": float("nan")}

            sample_rate, audio = wavfile.read(wav_path)
            mfcc = _mfcc(audio, sample_rate)
            min_length = min(len(images), math.floor(len(audio) / 640))
            last_frame = min_length - 5
            if last_frame <= 0:
                return {"lse_offset": float("nan"), "lse_confidence": float("nan"), "lse_distance": float("nan")}

            im = np.stack(images, axis=3)
            im = np.expand_dims(im, axis=0)
            im = np.transpose(im, (0, 3, 4, 1, 2))
            imtv = torch.from_numpy(im.astype(np.float32)).to(self.device)
            cct = torch.from_numpy(mfcc[None, None].astype(np.float32)).to(self.device)

            im_feat = []
            cc_feat = []
            with torch.no_grad():
                for start in range(0, last_frame, self.batch_size):
                    end = min(last_frame, start + self.batch_size)
                    im_batch = [imtv[:, :, frame:frame + 5] for frame in range(start, end)]
                    cc_batch = [cct[:, :, :, frame * 4:frame * 4 + 20] for frame in range(start, end)]
                    im_feat.append(self.model.forward_lip(torch.cat(im_batch, 0)).detach().cpu())
                    cc_feat.append(self.model.forward_aud(torch.cat(cc_batch, 0)).detach().cpu())
            im_feat = torch.cat(im_feat, 0)
            cc_feat = torch.cat(cc_feat, 0)
            dists = _calc_pdist(im_feat, cc_feat, self.vshift)
            mdist = torch.mean(torch.stack(dists, 1), 1)
            minval, minidx = torch.min(mdist, 0)
            offset = self.vshift - minidx
            confidence = torch.median(mdist) - minval
            fdist = np.stack([dist[minidx].numpy() for dist in dists])
            _ = medfilt(torch.median(mdist).numpy() - fdist, kernel_size=9)
            return {
                "lse_offset": float(offset.numpy()),
                "lse_confidence": float(confidence.numpy()),
                "lse_distance": float(minval.numpy()),
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
