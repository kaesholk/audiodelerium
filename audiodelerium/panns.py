"""
PANNs (Pretrained Audio Neural Networks) CNN14 Architecture for Audio DeepDream.
Trained on Google AudioSet (527 sound classes) for audio-native feature inversion,
sound event targeting, and acoustic layer energy maximization.
"""

import csv
import math
from pathlib import Path
import re
from typing import Dict, Optional, Tuple, Union
import urllib.request
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as aF
from tqdm import tqdm


PANNS_ZENODO_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
WAVEGRAM_ZENODO_URL = "https://zenodo.org/record/3987831/files/Wavegram_Cnn14_mAP%3D0.389.pth?download=1"
AUDIOSET_LABELS_URL = "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv"


def _get_cache_dir() -> Path:
    """Returns the local cache directory for audiodelerium weights and metadata."""
    cache_dir = Path.home() / ".cache" / "audiodelerium" / "panns"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _download_file(url: str, dest_path: Path, desc: str) -> bool:
    """Downloads a file atomically with a progress bar and browser User-Agent header."""
    if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        return True
    print(f"\nDownloading {desc} to {dest_path}...")
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            total_size = int(resp.headers.get("content-length", 0))
            with open(tmp_path, "wb") as f, tqdm(
                total=total_size, unit="B", unit_scale=True, desc=desc
            ) as pbar:
                while True:
                    chunk = resp.read(1024 * 64)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))
        tmp_path.replace(dest_path)
        return True
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        print(f"Warning: Download failed ({e}).")
        return False


class STFT(nn.Module):
    """
    Differentiable STFT implemented with 1D convolutions matching official torchlibrosa/PANNs.
    Uses frozen conv_real and conv_imag weight kernels.
    """

    def __init__(self, n_fft: int = 1024, hop_length: int = 320):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        out_channels = n_fft // 2 + 1
        self.conv_real = nn.Conv1d(
            in_channels=1,
            out_channels=out_channels,
            kernel_size=n_fft,
            stride=hop_length,
            bias=False,
        )
        self.conv_imag = nn.Conv1d(
            in_channels=1,
            out_channels=out_channels,
            kernel_size=n_fft,
            stride=hop_length,
            bias=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        window = torch.hann_window(self.n_fft, periodic=True)
        t = torch.arange(self.n_fft).float()
        k = torch.arange(self.n_fft // 2 + 1).unsqueeze(1).float()
        real = torch.cos(2 * math.pi * k * t / self.n_fft) * window
        imag = -torch.sin(2 * math.pi * k * t / self.n_fft) * window
        self.conv_real.weight.data = real.unsqueeze(1)
        self.conv_imag.weight.data = imag.unsqueeze(1)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (batch, 1, data_length)
        x = F.pad(x, (self.n_fft // 2, self.n_fft // 2), mode="reflect")
        real = self.conv_real(x)
        imag = self.conv_imag(x)
        real = real.unsqueeze(1).transpose(2, 3)
        imag = imag.unsqueeze(1).transpose(2, 3)
        return real, imag


class Spectrogram(nn.Module):
    """Calculates power spectrogram matching official torchlibrosa."""

    def __init__(self, n_fft: int = 1024, hop_length: int = 320):
        super().__init__()
        self.stft = STFT(n_fft=n_fft, hop_length=hop_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        real, imag = self.stft(x)
        return real ** 2 + imag ** 2


class LogmelFilterBank(nn.Module):
    """
    Applies Mel filterbank matrix and converts power spectrogram to decibels (dB),
    matching official PANNs Cnn14 (ref=1.0, amin=1e-10, top_db=None).
    """

    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 1024,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 14000.0,
    ):
        super().__init__()
        fb = aF.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            sample_rate=sample_rate,
            norm="slaney",
            mel_scale="slaney",
        )
        self.register_buffer("melW", fb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 1, time, freq_bins)
        mel = torch.matmul(x, self.melW)
        return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))


class ConvBlock(nn.Module):
    """Dual-convolution block matching official PANNs Cnn14 specification."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=(3, 3),
            stride=(1, 1),
            padding=(1, 1),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: Tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_size != (1, 1):
            x = F.avg_pool2d(x, kernel_size=pool_size)
        return x


class ConvPreWavBlock(nn.Module):
    """Dual 1D convolutional block matching official PANNs Wavegram frontend."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.conv2 = nn.Conv1d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=1,
            dilation=2,
            padding=2,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor, pool_size: int = 4) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_size > 1:
            x = F.max_pool1d(x, kernel_size=pool_size)
        return x


class _AudioSetBaseModel(nn.Module):
    """Base class for AudioSet classification models containing label indexing and downloading."""

    def __init__(self, sample_rate: int = 32000, classes_num: int = 527):
        super().__init__()
        self.sample_rate = sample_rate
        self.classes_num = classes_num
        self.labels: Dict[int, str] = {}
        self._load_audioset_labels()

    def _load_audioset_labels(self) -> None:
        """Loads 527 AudioSet class labels from local cache or downloads them."""
        cache_dir = _get_cache_dir()
        labels_path = cache_dir / "class_labels_indices.csv"

        if not labels_path.exists():
            tmp_path = labels_path.with_name(labels_path.name + ".tmp")
            try:
                req = urllib.request.Request(
                    AUDIOSET_LABELS_URL,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    tmp_path.write_bytes(resp.read())
                tmp_path.replace(labels_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)

        if labels_path.exists():
            try:
                with open(labels_path, "r", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    next(reader)  # Header: index,mid,display_name
                    for row in reader:
                        if len(row) >= 3:
                            self.labels[int(row[0])] = row[2]
            except Exception:
                pass

        # Fallback minimal labels if offline
        if not self.labels:
            self.labels.update({
                0: "Speech",
                81: "Cat",
                137: "Music",
                138: "Musical instrument",
                140: "Guitar",
                141: "Electric guitar",
                153: "Piano",
                158: "Synthesizer",
                164: "Drum",
                286: "Thunderstorm",
                289: "Rain",
            })

    def get_class_index(self, target: Union[int, str]) -> int:
        """Finds class index by integer ID (int or numeric string) or case-insensitive name match."""
        if isinstance(target, int):
            if 0 <= target < self.classes_num:
                return target
            raise ValueError(f"Class index {target} out of range (0-{self.classes_num-1})")

        target_str = str(target).strip()
        if re.fullmatch(r"-?\d+", target_str):
            idx = int(target_str)
            if 0 <= idx < self.classes_num:
                return idx
            raise ValueError(f"Class index {idx} out of range (0-{self.classes_num-1})")

        target_lower = target_str.lower()
        for idx, name in self.labels.items():
            if name.lower() == target_lower:
                return idx
        for idx, name in self.labels.items():
            if target_lower in name.lower():
                return idx

        raise ValueError(f"Could not find AudioSet class matching '{target}'")

    def _load_checkpoint(self, url: str, filename: str, desc: str, model_label: str) -> None:
        """Downloads and loads pretrained Zenodo weights into matching PyTorch layers."""
        ckpt_path = _get_cache_dir() / filename
        if not ckpt_path.exists() or ckpt_path.stat().st_size <= 1_000_000:
            _download_file(url, ckpt_path, desc)

        if ckpt_path.exists() and ckpt_path.stat().st_size > 1_000_000:
            try:
                ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                state_dict = ckpt["model"] if "model" in ckpt else ckpt
                model_state = self.state_dict()
                filtered = {
                    k: v for k, v in state_dict.items()
                    if k in model_state and v.shape == model_state[k].shape
                }
                self.load_state_dict(filtered, strict=False)
                print(f"Loaded {len(filtered)} layers into {model_label} successfully.")
            except Exception as e:
                print(f"Warning: Failed to load {model_label} checkpoint: {e}")

    def _freeze_on_device(self, device: torch.device) -> None:
        self.to(device).eval()
        for p in self.parameters():
            p.requires_grad = False

    @staticmethod
    def _prepare_waveform(waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.dim() == 3 and waveform.shape[1] > 1:
            waveform = waveform.mean(dim=1)
        elif waveform.dim() == 3 and waveform.shape[1] == 1:
            waveform = waveform.squeeze(1)
        return waveform.unsqueeze(1)

    def _finalize_output(
        self,
        x: torch.Tensor,
        activations: Dict[str, torch.Tensor],
        target_layer: Optional[str] = None,
        extra_outputs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        x = torch.mean(x, dim=3)
        x1, _ = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        pooled = x1 + x2

        h1 = F.relu_(self.fc1(pooled))
        activations["fc1"] = h1
        logits = self.fc_audioset(h1)

        output = {
            "clipwise_output": torch.sigmoid(logits),
            "logits": logits,
            "embedding": h1,
            "activations": activations,
        }
        if extra_outputs:
            output.update(extra_outputs)
        if target_layer and target_layer in activations:
            output["target_activation"] = activations[target_layer]
        return output


class PANNsCNN14(_AudioSetBaseModel):
    """
    PANNs CNN14 model with 6 convolutional blocks, 2048-dim latent space,
    and 527 AudioSet classification outputs.
    """

    VALID_LAYERS = (
        "conv_block1",
        "conv_block2",
        "conv_block3",
        "conv_block4",
        "conv_block5",
        "conv_block6",
        "fc1",
    )

    def __init__(
        self,
        sample_rate: int = 32000,
        n_fft: int = 1024,
        hop_length: int = 320,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 14000.0,
        classes_num: int = 527,
        load_pretrained: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(sample_rate=sample_rate, classes_num=classes_num)
        self.device = device

        self.spectrogram_extractor = Spectrogram(n_fft=n_fft, hop_length=hop_length)
        self.logmel_extractor = LogmelFilterBank(
            sample_rate=sample_rate,
            n_fft=n_fft,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )

        # Backbone layers matching Cnn14 state_dict keys exactly
        self.bn0 = nn.BatchNorm2d(n_mels)
        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock(in_channels=64, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

        if load_pretrained:
            self._load_checkpoint(
                PANNS_ZENODO_URL,
                "Cnn14_mAP=0.431.pth",
                "Cnn14_mAP=0.431.pth (~312 MB)",
                "PANNs CNN14",
            )

        self._freeze_on_device(device)

    def forward(
        self,
        waveform: torch.Tensor,
        target_layer: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        waveform: (samples,), (batch, samples), or (batch, channels, samples) at 32 kHz.
        Returns:
          clipwise_output: (batch, 527) predicted class probabilities in [0, 1]
          logits: (batch, 527) unnormalized class logits
          embedding: (batch, 2048) audio latent embedding
          activations: dict of tapped feature maps
          target_activation: (optional) tapped feature map if target_layer specified
        """
        x_in = self._prepare_waveform(waveform)
        stft_real, stft_imag = self.spectrogram_extractor.stft(x_in)
        spec = stft_real ** 2 + stft_imag ** 2
        x = self.logmel_extractor(spec)

        # Batch norm over mel dimension
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)

        activations = {}
        for name, block in (
            ("conv_block1", self.conv_block1),
            ("conv_block2", self.conv_block2),
            ("conv_block3", self.conv_block3),
            ("conv_block4", self.conv_block4),
            ("conv_block5", self.conv_block5),
            ("conv_block6", self.conv_block6),
        ):
            x = block(x, pool_size=(2, 2))
            activations[name] = x

        return self._finalize_output(
            x,
            activations,
            target_layer=target_layer,
            extra_outputs={"stft_real": stft_real, "stft_imag": stft_imag},
        )


class WavegramCNN14(_AudioSetBaseModel):
    """
    PANNs Wavegram-CNN14 model trained on AudioSet.
    Operates directly on the raw waveform in the time domain using learnable 1D filterbanks
    and 2D convolutions, preserving phase coherence and avoiding STFT magnitude discarding.
    """

    VALID_LAYERS = (
        "pre_conv0",
        "pre_block1",
        "pre_block2",
        "pre_block3",
        "pre_block4",
        "conv_block2",
        "conv_block3",
        "conv_block4",
        "conv_block5",
        "conv_block6",
        "fc1",
    )

    def __init__(
        self,
        sample_rate: int = 32000,
        classes_num: int = 527,
        load_pretrained: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(sample_rate=sample_rate, classes_num=classes_num)
        self.device = device

        # Wavegram 1D frontend
        self.pre_conv0 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=11, stride=5, padding=5, bias=False)
        self.pre_bn0 = nn.BatchNorm1d(64)
        self.pre_block1 = ConvPreWavBlock(64, 64)
        self.pre_block2 = ConvPreWavBlock(64, 128)
        self.pre_block3 = ConvPreWavBlock(128, 128)
        self.pre_block4 = ConvBlock(in_channels=4, out_channels=64)

        # Retained for state_dict parity with the official Wavegram_Cnn14 checkpoint (unused in forward)
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)

        self.conv_block2 = ConvBlock(in_channels=64, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

        if load_pretrained:
            self._load_checkpoint(
                WAVEGRAM_ZENODO_URL,
                "Wavegram_Cnn14_mAP=0.389.pth",
                "Wavegram_Cnn14_mAP=0.389.pth (~309 MB)",
                "PANNs Wavegram-CNN14",
            )

        self._freeze_on_device(device)

    def forward(
        self,
        waveform: torch.Tensor,
        target_layer: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        waveform: (samples,), (batch, samples), or (batch, channels, samples) at 32 kHz.
        Returns:
          clipwise_output: (batch, 527) predicted class probabilities in [0, 1]
          logits: (batch, 527) unnormalized class logits
          embedding: (batch, 2048) audio latent embedding
          activations: dict of tapped feature maps
          target_activation: (optional) tapped feature map if target_layer specified
        """
        x_in = self._prepare_waveform(waveform)
        activations = {}

        # 1. 1D Raw Waveform Frontend
        a0 = F.relu_(self.pre_bn0(self.pre_conv0(x_in)))
        activations["pre_conv0"] = a0
        a1 = self.pre_block1(a0, pool_size=4)
        activations["pre_block1"] = a1
        a2 = self.pre_block2(a1, pool_size=4)
        activations["pre_block2"] = a2
        a3 = self.pre_block3(a2, pool_size=4)
        activations["pre_block3"] = a3

        # 2. Reshape into 2D time-frequency wavegram (B, 4, T, 32)
        a4 = a3.reshape((a3.shape[0], -1, 32, a3.shape[-1])).transpose(2, 3)
        a4 = self.pre_block4(a4, pool_size=(2, 1))
        activations["pre_block4"] = a4

        # 3. 2D CNN Backbone
        x = a4
        for name, block, pool in (
            ("conv_block2", self.conv_block2, (2, 2)),
            ("conv_block3", self.conv_block3, (2, 2)),
            ("conv_block4", self.conv_block4, (2, 2)),
            ("conv_block5", self.conv_block5, (2, 2)),
            ("conv_block6", self.conv_block6, (1, 1)),
        ):
            x = block(x, pool_size=pool)
            activations[name] = x

        return self._finalize_output(x, activations, target_layer=target_layer)


def load_model(
    model_name: str = "wavegram",
    sample_rate: int = 32000,
    classes_num: int = 527,
    load_pretrained: bool = True,
    device: torch.device = torch.device("cpu"),
) -> Union[PANNsCNN14, WavegramCNN14]:
    """Loads either standard PANNs CNN14 (spectrogram) or Wavegram-CNN14 (raw waveform)."""
    clean_name = model_name.lower().replace("-", "").replace("_", "")
    if clean_name in ("wavegram", "wavegramcnn", "wavegramcnn14"):
        return WavegramCNN14(
            sample_rate=sample_rate,
            classes_num=classes_num,
            load_pretrained=load_pretrained,
            device=device,
        )
    elif clean_name in ("cnn14", "panns", "pannscnn14"):
        return PANNsCNN14(
            sample_rate=sample_rate,
            classes_num=classes_num,
            load_pretrained=load_pretrained,
            device=device,
        )
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from 'wavegram' or 'cnn14'.")
