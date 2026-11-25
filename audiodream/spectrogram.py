"""
Differentiable Spectrogram Transformations & Audio Inversion for Audio DeepDream.
Provides STFT decomposition, phase recombination, Griffin-Lim phase estimation,
and spectrogram comparison plotting.
"""

from pathlib import Path
from typing import Optional, Tuple, Union
import warnings
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def audio_to_stft(
    waveform: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    window: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes complex STFT and decomposes into magnitude and phase.
    waveform: (channels, samples) or (batch, channels, samples)
    Returns:
      magnitude: shape matching STFT (batch, channels, freq_bins, time_frames)
      phase: angle in radians [-pi, pi]
    """
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0).unsqueeze(0)
    elif waveform.dim() == 2:
        waveform = waveform.unsqueeze(0)

    device = waveform.device
    if window is None:
        window = torch.hann_window(n_fft, device=device)

    # Flatten batch and channel for stft: (B*C, T)
    b, c, t = waveform.shape
    wave_flat = waveform.view(b * c, t)

    stft = torch.stft(
        wave_flat,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    # stft shape: (B*C, freq_bins, time_frames)
    freq_bins, time_frames = stft.shape[-2], stft.shape[-1]
    stft = stft.view(b, c, freq_bins, time_frames)

    magnitude = torch.abs(stft)
    phase = torch.angle(stft)
    return magnitude, phase


def stft_to_audio(
    magnitude: torch.Tensor,
    phase: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    length: Optional[int] = None,
    window: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Recombines magnitude and phase into complex STFT and inverts to audio waveform.
    Returns: (batch, channels, samples)
    """
    device = magnitude.device
    if window is None:
        window = torch.hann_window(n_fft, device=device)

    b, c, freq_bins, time_frames = magnitude.shape
    mag_flat = magnitude.view(b * c, freq_bins, time_frames)
    phase_flat = phase.view(b * c, freq_bins, time_frames)

    complex_stft = torch.polar(mag_flat, phase_flat)
    waveform_flat = torch.istft(
        complex_stft,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        length=length,
    )
    return waveform_flat.view(b, c, -1)



def griffin_lim_refine(
    magnitude: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 512,
    num_iters: int = 16,
    init_phase: Optional[torch.Tensor] = None,
    length: Optional[int] = None,
) -> torch.Tensor:
    """
    Applies Griffin-Lim phase estimation algorithm, optionally warm-started from init_phase.
    magnitude: (batch, channels, F, T)
    Returns refined phase: (batch, channels, F, T)
    """
    device = magnitude.device
    window = torch.hann_window(n_fft, device=device)
    b, c, f, t_frames = magnitude.shape
    mag_flat = magnitude.view(b * c, f, t_frames)

    if init_phase is not None:
        phase_flat = init_phase.view(b * c, f, t_frames)
    else:
        phase_flat = (torch.rand_like(mag_flat) * 2.0 - 1.0) * np.pi

    for _ in range(num_iters):
        complex_spec = torch.polar(mag_flat, phase_flat)
        wav = torch.istft(complex_spec, n_fft=n_fft, hop_length=hop_length, window=window, length=length)
        new_spec = torch.stft(wav, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
        phase_flat = torch.angle(new_spec)

    return phase_flat.view(b, c, f, t_frames)


def plot_spectrogram_comparison(
    orig_waveform: np.ndarray,
    dreamed_waveform: np.ndarray,
    sr: int,
    output_path: Union[str, Path],
    title: str = "Audio DeepDream Spectrogram Comparison",
) -> Path:
    """
    Plots before/after waveforms and spectrograms side-by-side.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to mono for clean visualization
    orig_mono = orig_waveform.mean(axis=1) if orig_waveform.ndim > 1 and orig_waveform.shape[1] > 1 else orig_waveform.flatten()
    dreamed_mono = dreamed_waveform.mean(axis=1) if dreamed_waveform.ndim > 1 and dreamed_waveform.shape[1] > 1 else dreamed_waveform.flatten()

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), dpi=150)
    plt.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

    # 1. Waveform plots
    time_orig = np.linspace(0, len(orig_mono) / sr, len(orig_mono))
    time_dream = np.linspace(0, len(dreamed_mono) / sr, len(dreamed_mono))

    axes[0, 0].plot(time_orig, orig_mono, color="#1f77b4", alpha=0.85, lw=0.8)
    axes[0, 0].set_title("Original Waveform", fontsize=11, fontweight="semibold")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(-1.05, 1.05)

    axes[0, 1].plot(time_dream, dreamed_mono, color="#d62728", alpha=0.85, lw=0.8)
    axes[0, 1].set_title("Dreamed Waveform", fontsize=11, fontweight="semibold")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(-1.05, 1.05)

    # 2. Spectrogram plots
    with np.errstate(divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pxx_orig, freqs_orig, bins_orig, im_orig = axes[1, 0].specgram(
            orig_mono, NFFT=1024, Fs=sr, noverlap=512, cmap="inferno"
        )
        axes[1, 0].set_title("Original Spectrogram", fontsize=11, fontweight="semibold")
        axes[1, 0].set_xlabel("Time (s)")
        axes[1, 0].set_ylabel("Frequency (Hz)")
        axes[1, 0].set_ylim(0, min(sr // 2, 12000))

        pxx_dream, freqs_dream, bins_dream, im_dream = axes[1, 1].specgram(
            dreamed_mono, NFFT=1024, Fs=sr, noverlap=512, cmap="inferno"
        )
        axes[1, 1].set_title("Dreamed Spectrogram", fontsize=11, fontweight="semibold")
        axes[1, 1].set_xlabel("Time (s)")
        axes[1, 1].set_ylabel("Frequency (Hz)")
        axes[1, 1].set_ylim(0, min(sr // 2, 12000))

    plt.tight_layout()
    plt.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path
