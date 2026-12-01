"""
AudioDelirium: Differentiable Audio DeepDream in Python.
Audio-Native Neural Synthesis & Activation Maximization (PANNs CNN14).
"""

from .engine import (
    AudioDeliriumEngine,
    build_spectral_mask,
    load_audio,
    parse_f0,
    phase_continuity_loss,
)
from .panns import PANNsCNN14, WavegramCNN14, load_model
from .spectrogram import (
    audio_to_stft,
    griffin_lim_refine,
    plot_spectrogram_comparison,
    stft_to_audio,
)

__version__ = "0.1.0"

__all__ = [
    "AudioDeliriumEngine",
    "load_audio",
    "PANNsCNN14",
    "WavegramCNN14",
    "load_model",
    "parse_f0",
    "phase_continuity_loss",
    "build_spectral_mask",
    "audio_to_stft",
    "stft_to_audio",
    "griffin_lim_refine",
    "plot_spectrogram_comparison",
]
