"""
Reproducible Evaluation & Publication Figure Generator for AudioDelirium / AudioDelirium.

Runs controlled white-noise (and optional musical-source) probing experiments across:
  1. layers    - Layer-wise receptive field / spectral-temporal atlas (Wavegram & CNN14)
  2. channels  - Single-layer channel specialization scatter & contrasting examples
  3. schedules - Coarse-to-fine (conv_block6 -> conv_block1) vs. single-layer & fine-to-coarse
  4. ablations - Wavegram vs. CNN14, frequency conditioning (linear/log/harmonic), varispeed
  5. phase     - Phase continuity regularization & Griffin-Lim reconstruction modes
  6. classes   - Classifier-guided AudioSet transformation on musical source
  7. ducking   - Phase-regularized spectral ducking / sidechain mechanism on 808 drum loop

Outputs:
  - Raw audio files & per-run summaries in <out_dir>/runs/...
  - Per-run quantitative descriptors in <out_dir>/metrics.csv and <out_dir>/metrics.json
  - Aggregated condition statistics in <out_dir>/summary_by_condition.csv
  - Publication-ready matplotlib figures in <out_dir>/figures/

Usage examples:
  # Run full evaluation suite (recommended on GPU)
  python scripts/evaluate_paper.py --out-dir results/paper_eval

  # Quick smoke test (1 seed, fewer steps, fewer channels)
  python scripts/evaluate_paper.py --out-dir results/paper_eval_quick --quick

  # Regenerate figures & metrics from existing audio runs without re-running optimization
  python scripts/evaluate_paper.py --out-dir results/paper_eval --figures-only
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import signal
import soundfile as sf
import torch
import torchaudio.functional as aF

from audiodelirium.engine import AudioDeliriumEngine, load_audio, phase_continuity_loss
from audiodelirium.panns import load_model


# ---------------------------------------------------------------------------
# Reproducibility & Input Preparation
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_reference_noise_wav(path: Path, duration_s: float = 1.5, sr: int = 32000, seed: int = 0) -> Path:
    """Creates a deterministic reference WAV used solely to establish duration & sample rate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = int(round(duration_s * sr))
    if not path.exists() or sf.info(str(path)).frames != samples:
        rng = np.random.default_rng(seed)
        noise = (rng.standard_normal(samples) * 0.05).astype(np.float32)
        sf.write(str(path), noise, sr, subtype="PCM_16")
    return path


def ensure_musical_excerpt_wav(src_path: Path, dest_path: Path, max_duration_s: float = 1.5) -> Path:
    """Extracts a deterministic prefix excerpt from a musical source file so evaluation duration matches white noise."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    data, sr = load_audio(src_path)
    max_samples = min(len(data), max(1, int(round(max_duration_s * sr))))
    if not dest_path.exists() or sf.info(str(dest_path)).frames != max_samples:
        excerpt = data[:max_samples].astype(np.float32)
        sf.write(str(dest_path), excerpt, sr, subtype="PCM_16")
    return dest_path


def ensure_drum_loop_wav(src_path: Path, dest_path: Path) -> Path:
    """Preserves the full drum loop WAV inside <out_dir>/inputs for reproducible ducking analysis."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.suffix.lower() == ".wav":
        if not dest_path.exists() or dest_path.stat().st_size != src_path.stat().st_size:
            shutil.copy2(str(src_path), str(dest_path))
    else:
        data, sr = load_audio(src_path)
        if not dest_path.exists() or sf.info(str(dest_path)).frames != len(data):
            sf.write(str(dest_path), data.astype(np.float32), sr, subtype="PCM_16")
    return dest_path


# ---------------------------------------------------------------------------
# Quantitative Acoustic & Diversity Descriptors (NumPy / SciPy / PyTorch)
# ---------------------------------------------------------------------------

def _to_mono_float(wav: np.ndarray) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav.astype(np.float64)


def compute_audio_descriptors(wav_path: Path, target_sr: int = 32000) -> Dict[str, float]:
    """
    Computes spectral, temporal, modulation, and phase-coherence descriptors
    at a uniform target_sr without external dependencies beyond NumPy/SciPy/PyTorch.
    """
    data, sr = load_audio(wav_path)
    x = _to_mono_float(data)
    if sr != target_sr:
        frac = Fraction(target_sr / sr).limit_denominator(512)
        x_t = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        if frac.numerator != frac.denominator:
            x_t = aF.resample(x_t, orig_freq=frac.denominator, new_freq=frac.numerator)
        x = x_t.squeeze(0).numpy().astype(np.float64)
        sr = target_sr
    if len(x) < 2048:
        x = np.pad(x, (0, 2048 - len(x)))

    rms_total = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    peak_total = float(np.max(np.abs(x)) + 1e-12)

    # STFT for frame-wise spectral & temporal descriptors
    n_fft = 2048
    hop = 512
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    num_frames = max(1, 1 + (len(x) - n_fft) // hop)
    frames = np.stack([x[i * hop : i * hop + n_fft] * win for i in range(num_frames)], axis=0)
    spec_complex = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec_complex) + 1e-10
    power = mag ** 2

    # Frame energy & silence masking (focus spectral stats on active frames if non-silent)
    frame_energy = np.sum(power, axis=1)
    active = frame_energy > (0.01 * np.max(frame_energy) + 1e-12)
    if not np.any(active):
        active = np.ones(num_frames, dtype=bool)

    mag_act = mag[active]
    pow_act = power[active]
    pow_sum = np.sum(pow_act, axis=1, keepdims=True) + 1e-12
    mag_sum = np.sum(mag_act, axis=1, keepdims=True) + 1e-12

    # 1. Spectral Centroid & Bandwidth
    centroids = np.sum(mag_act * freqs[None, :], axis=1) / mag_sum[:, 0]
    centroid_hz = float(np.mean(centroids))
    centroid_std_hz = float(np.std(centroids))

    bandwidths = np.sqrt(
        np.sum(mag_act * ((freqs[None, :] - centroids[:, None]) ** 2), axis=1) / mag_sum[:, 0]
    )
    bandwidth_hz = float(np.mean(bandwidths))

    # 2. Spectral Roll-off (85%)
    cum_pow = np.cumsum(pow_act, axis=1) / pow_sum
    rolloff_idx = np.argmax(cum_pow >= 0.85, axis=1)
    rolloff_hz = float(np.mean(freqs[rolloff_idx]))

    # 3. Spectral Flatness (geometric mean / arithmetic mean of power)
    geom_mean = np.exp(np.mean(np.log(pow_act + 1e-12), axis=1))
    arith_mean = np.mean(pow_act, axis=1) + 1e-12
    flatness = float(np.mean(geom_mean / arith_mean))

    # 4. High-frequency energy ratio (> 6 kHz)
    hf_mask = freqs >= 6000.0
    total_pow_all = float(np.sum(pow_act) + 1e-12)
    hf_ratio = float(np.sum(pow_act[:, hf_mask]) / total_pow_all) if np.any(hf_mask) else 0.0

    # 5. Harmonic comb concentration (relative to A2=110 Hz, for harmonic ablation)
    f0 = 110.0
    harm_mask = np.zeros_like(freqs, dtype=bool)
    for k in range(1, int(5000.0 / f0) + 1):
        harm_mask |= np.abs(freqs - k * f0) <= 12.0
    band_5k = freqs <= 5000.0
    harmonic_ratio_a2 = float(
        np.sum(pow_act[:, harm_mask]) / (np.sum(pow_act[:, band_5k]) + 1e-12)
    )

    # 6. Temporal envelope dynamics
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    env_mean = float(np.mean(frame_rms))
    env_std = float(np.std(frame_rms))
    env_cv = float(env_std / (env_mean + 1e-12))
    env_crest = float(np.max(frame_rms) / (env_mean + 1e-12))
    waveform_crest_db = float(20.0 * np.log10(peak_total / rms_total))

    # 7. Zero-crossing rate (Hz equivalent / normalized)
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.float64)))))

    # 8. Spectral Flux (normalized frame-to-frame spectral change)
    mag_norm = mag / (np.linalg.norm(mag, axis=1, keepdims=True) + 1e-10)
    if len(mag_norm) > 1:
        flux = np.sqrt(np.sum(np.diff(mag_norm, axis=0) ** 2, axis=1))
        flux_mean = float(np.mean(flux))
        flux_std = float(np.std(flux))
    else:
        flux_mean, flux_std = 0.0, 0.0

    # 9. Temporal Non-Stationarity (mean pairwise cosine distance of log-power frames)
    log_pow = np.log10(power + 1e-8)
    # Downsample frames slightly if long to keep pairwise matrix O(1)
    if len(log_pow) > 200:
        idx = np.linspace(0, len(log_pow) - 1, 200, dtype=int)
        lp_sub = log_pow[idx]
    else:
        lp_sub = log_pow
    lp_centered = lp_sub - np.mean(lp_sub, axis=1, keepdims=True)
    lp_norm = lp_centered / (np.linalg.norm(lp_centered, axis=1, keepdims=True) + 1e-10)
    if len(lp_norm) >= 2:
        sim_mat = lp_norm @ lp_norm.T
        triu = sim_mat[np.triu_indices(len(lp_norm), k=1)]
        temporal_nonstationarity = float(1.0 - np.mean(triu))
    else:
        temporal_nonstationarity = 0.0

    # 10. Envelope Modulation Spectrum (slow <4 Hz vs mid 4-20 Hz vs fast >20 Hz)
    env_sr = sr / hop  # ~62.5 Hz at 32kHz
    env_zero = frame_rms - np.mean(frame_rms)
    if len(env_zero) >= 8:
        mod_freqs = np.fft.rfftfreq(len(env_zero), d=1.0 / env_sr)
        mod_pow = np.abs(np.fft.rfft(env_zero)) ** 2
        mod_total = float(np.sum(mod_pow[mod_freqs >= 0.2]) + 1e-12)
        mod_slow_ratio = float(np.sum(mod_pow[(mod_freqs >= 0.2) & (mod_freqs < 4.0)]) / mod_total)
        mod_mid_ratio = float(np.sum(mod_pow[(mod_freqs >= 4.0) & (mod_freqs < 20.0)]) / mod_total)
        mod_fast_ratio = float(np.sum(mod_pow[mod_freqs >= 20.0]) / mod_total)
    else:
        mod_slow_ratio = mod_mid_ratio = mod_fast_ratio = 0.0

    # 11. Second-order Inter-frame Phase Continuity Error (instantaneous frequency smoothness)
    n_fft_p, hop_p = 1024, 320
    if len(x) >= n_fft_p + 2 * hop_p:
        win_p = np.hanning(n_fft_p)
        nf_p = 1 + (len(x) - n_fft_p) // hop_p
        fr_p = np.stack([x[i * hop_p : i * hop_p + n_fft_p] * win_p for i in range(nf_p)], axis=0)
        stft_p = np.fft.rfft(fr_p, axis=1)
        r0, i0 = stft_p[:-1].real, stft_p[:-1].imag
        r1, i1 = stft_p[1:].real, stft_p[1:].imag
        pr = r1 * r0 + i1 * i0
        pi_ = i1 * r0 - r1 * i0
        pr0, pi0 = pr[:-1], pi_[:-1]
        pr1, pi1 = pr[1:], pi_[1:]
        re_acc = pr1 * pr0 + pi1 * pi0
        mag0 = np.sqrt(pr0 ** 2 + pi0 ** 2 + 1e-12)
        mag1 = np.sqrt(pr1 ** 2 + pi1 ** 2 + 1e-12)
        mag_prod = mag0 * mag1
        cos_err = re_acc / (mag_prod + 1e-8)
        phase_err = float(np.sum((1.0 - cos_err) * mag_prod) / (np.sum(mag_prod) + 1e-8))
    else:
        phase_err = 0.0

    return {
        "rms": rms_total,
        "centroid_hz": centroid_hz,
        "centroid_std_hz": centroid_std_hz,
        "bandwidth_hz": bandwidth_hz,
        "rolloff85_hz": rolloff_hz,
        "flatness": flatness,
        "hf_ratio_6k": hf_ratio,
        "harmonic_ratio_a2": harmonic_ratio_a2,
        "env_cv": env_cv,
        "env_crest": env_crest,
        "waveform_crest_db": waveform_crest_db,
        "zcr": zcr,
        "flux_mean": flux_mean,
        "flux_std": flux_std,
        "temporal_nonstationarity": temporal_nonstationarity,
        "mod_slow_ratio": mod_slow_ratio,
        "mod_mid_ratio": mod_mid_ratio,
        "mod_fast_ratio": mod_fast_ratio,
        "phase_error": phase_err,
    }


@torch.no_grad()
def compute_panns_embeddings(
    wav_paths: Sequence[Path],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes 2048-dim PANNs CNN14 embeddings and Synthesizer class probabilities."""
    if not wav_paths:
        return np.zeros((0, 2048), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    model = load_model("cnn14", sample_rate=32000, load_pretrained=True, device=device)
    model.eval()
    synth_idx = model.get_class_index("Synthesizer")
    embs = []
    synth_probs = []
    for p in wav_paths:
        data, sr = load_audio(p)
        mono = data.mean(axis=1) if data.ndim > 1 else data
        t = torch.from_numpy(mono.astype(np.float32)).unsqueeze(0).to(device)
        if sr != 32000:
            t = aF.resample(t, orig_freq=sr, new_freq=32000)
        out = model(t)
        embs.append(out["embedding"].squeeze(0).cpu().numpy())
        synth_probs.append(float(out["clipwise_output"][0, synth_idx].item()))
    return np.stack(embs, axis=0), np.array(synth_probs, dtype=np.float32)


def mean_pairwise_cosine_distance(embs: np.ndarray) -> float:
    if len(embs) < 2:
        return 0.0
    norm = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10)
    sim = norm @ norm.T
    n = len(embs)
    triu = sim[np.triu_indices(n, k=1)]
    return float(np.mean(1.0 - triu))


# ---------------------------------------------------------------------------
# Experiment Definitions & Runner
# ---------------------------------------------------------------------------

WAVEGRAM_LAYERS = [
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
    "class",
]

CNN14_LAYERS = [
    "conv_block1",
    "conv_block2",
    "conv_block3",
    "conv_block4",
    "conv_block5",
    "conv_block6",
    "class",
]

DEFAULT_CHANNELS = [0, 4, 8, 12, 16, 24, 32, 42, 48, 64, 80, 96, 112, 128, 160, 192]


def build_experiment_jobs(
    suites: List[str],
    ref_noise_wav: Path,
    musical_wav: Optional[Path],
    seeds: List[int],
    steps: int,
    schedule_steps: int,
    probe_cutoff: float,
    channel_layer: str,
    channels: List[int],
    drum_wav: Optional[Path] = None,
    ducking_steps: int = 50,
) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []

    if "layers" in suites:
        for model_type, layer_list in [("wavegram", WAVEGRAM_LAYERS), ("cnn14", CNN14_LAYERS)]:
            lr = 0.001 if model_type == "wavegram" else 0.005
            for layer_name in layer_list:
                for seed in seeds:
                    jobs.append({
                        "suite": "layers",
                        "condition": f"{model_type}:{layer_name}",
                        "label": layer_name,
                        "model_type": model_type,
                        "seed": seed,
                        "input_wav": ref_noise_wav,
                        "init_noise": True,
                        "orig_mix": 0.0,
                        "layer": None if layer_name == "class" else layer_name,
                        "layer_schedule": None,
                        "target_class": "Synthesizer" if layer_name == "class" else None,
                        "channel": None,
                        "freq_scale": "linear",
                        "freq_cutoff": probe_cutoff,
                        "f0": "A2",
                        "speed": 1.0,
                        "phase_weight": 0.5,
                        "steps": steps,
                        "lr": lr,
                    })

    if "channels" in suites:
        # Use single primary seed across all channels to map the channel space
        for ch in channels:
            for seed in seeds[:1]:
                jobs.append({
                    "suite": "channels",
                    "condition": f"wavegram:{channel_layer}:ch{ch}",
                    "label": f"ch {ch}",
                    "model_type": "wavegram",
                    "seed": seed,
                    "input_wav": ref_noise_wav,
                    "init_noise": True,
                    "orig_mix": 0.0,
                    "layer": channel_layer,
                    "layer_schedule": None,
                    "target_class": None,
                    "channel": ch,
                    "freq_scale": "linear",
                    "freq_cutoff": probe_cutoff,
                    "f0": "A2",
                    "speed": 1.0,
                    "phase_weight": 0.5,
                    "steps": steps,
                    "lr": 0.001,
                })

    if "schedules" in suites:
        sched_configs = [
            ("cnn14_single_fine", "Single Fine\n(conv_block1)", "cnn14", "conv_block1", None, 0.005),
            ("cnn14_single_coarse", "Single Coarse\n(conv_block6)", "cnn14", "conv_block6", None, 0.005),
            (
                "cnn14_fine_to_coarse",
                "Fine -> Coarse\n(block1 -> block6)",
                "cnn14",
                None,
                "conv_block1,conv_block2,conv_block3,conv_block4,conv_block5,conv_block6",
                0.005,
            ),
            (
                "cnn14_coarse_to_fine",
                "Coarse -> Fine\n(block6 -> block1)",
                "cnn14",
                None,
                "conv_block6,conv_block5,conv_block4,conv_block3,conv_block2,conv_block1",
                0.005,
            ),
            (
                "wavegram_coarse_to_fine",
                "Wavegram C2F\n(block6 -> pre1)",
                "wavegram",
                None,
                "conv_block6,conv_block5,conv_block4,conv_block3,conv_block2,pre_block4,pre_block2,pre_block1",
                0.001,
            ),
        ]
        for cond, label, mtype, layer_arg, sched_arg, lr in sched_configs:
            for seed in seeds:
                jobs.append({
                    "suite": "schedules",
                    "condition": cond,
                    "label": label,
                    "model_type": mtype,
                    "seed": seed,
                    "input_wav": ref_noise_wav,
                    "init_noise": True,
                    "orig_mix": 0.0,
                    "layer": layer_arg,
                    "layer_schedule": sched_arg,
                    "target_class": None,
                    "channel": None,
                    "freq_scale": "linear",
                    "freq_cutoff": probe_cutoff,
                    "f0": "A2",
                    "speed": 1.0,
                    "phase_weight": 0.5,
                    "steps": schedule_steps,
                    "lr": lr,
                })
        # Optional musical source comparison for coarse-to-fine vs single-layer
        if musical_wav is not None and musical_wav.exists():
            for cond, label, mtype, layer_arg, sched_arg, lr in sched_configs[:4]:
                jobs.append({
                    "suite": "schedules_musical",
                    "condition": f"musical_{cond}",
                    "label": label,
                    "model_type": mtype,
                    "seed": seeds[0],
                    "input_wav": musical_wav,
                    "init_noise": False,
                    "orig_mix": 1.0,
                    "layer": layer_arg,
                    "layer_schedule": sched_arg,
                    "target_class": None,
                    "channel": None,
                    "freq_scale": "linear",
                    "freq_cutoff": probe_cutoff,
                    "f0": "A2",
                    "speed": 1.0,
                    "phase_weight": 0.5,
                    "steps": schedule_steps,
                    "lr": lr,
                })

    if "ablations" in suites:
        ablation_configs = [
            # 1. Architecture comparison
            ("arch_cnn14", "CNN14 (Synth)", "cnn14", None, None, "Synthesizer", "linear", None, "A2", 1.0, 0.005),
            ("arch_wavegram", "Wavegram (Synth)", "wavegram", None, None, "Synthesizer", "linear", None, "A2", 1.0, 0.001),
            # 2. Frequency scale conditioning (uses default cutoffs: linear=8k, log=4.5k, harmonic=5k)
            ("scale_linear", "Scale: Linear", "wavegram", "conv_block3", None, None, "linear", None, "A2", 1.0, 0.001),
            ("scale_log", "Scale: Log (Pink)", "wavegram", "conv_block3", None, None, "log", None, "A2", 1.0, 0.001),
            ("scale_harmonic", "Scale: Harmonic (A2)", "wavegram", "conv_block3", None, None, "harmonic", None, "A2", 1.0, 0.001),
            # 3. Varispeed time pyramids
            ("speed_0.5", "Speed 0.5x (Micro)", "wavegram", "conv_block3", None, None, "linear", probe_cutoff, "A2", 0.5, 0.001),
            ("speed_1.0", "Speed 1.0x (Normal)", "wavegram", "conv_block3", None, None, "linear", probe_cutoff, "A2", 1.0, 0.001),
            ("speed_2.0", "Speed 2.0x (Macro)", "wavegram", "conv_block3", None, None, "linear", probe_cutoff, "A2", 2.0, 0.001),
        ]
        for cond, label, mtype, layer_arg, sched_arg, cls_arg, fscale, fcut, f0, spd, lr in ablation_configs:
            for seed in seeds:
                jobs.append({
                    "suite": "ablations",
                    "condition": cond,
                    "label": label,
                    "model_type": mtype,
                    "seed": seed,
                    "input_wav": ref_noise_wav,
                    "init_noise": True,
                    "orig_mix": 0.0,
                    "layer": layer_arg,
                    "layer_schedule": sched_arg,
                    "target_class": cls_arg,
                    "channel": None,
                    "freq_scale": fscale,
                    "freq_cutoff": fcut,
                    "f0": f0,
                    "speed": spd,
                    "phase_mode": "original",
                    "phase_weight": 0.5,
                    "steps": steps,
                    "lr": lr,
                })

    if "phase" in suites:
        phase_configs = [
            ("phase_none", "No Phase Reg\n(w=0.0, orig)", "original", 0.0),
            ("phase_w0.5", "Phase Loss\n(w=0.5, orig)", "original", 0.5),
            ("phase_w2.0", "Strong Phase\n(w=2.0, orig)", "original", 2.0),
            ("phase_hybrid", "Hybrid G-L\n(w=0.5, hybrid)", "hybrid", 0.5),
            ("phase_gl", "Full G-L\n(w=0.0, griffin-lim)", "griffin-lim", 0.0),
        ]
        for cond, label, pmode, pw in phase_configs:
            for seed in seeds:
                jobs.append({
                    "suite": "phase",
                    "condition": cond,
                    "label": label,
                    "model_type": "cnn14",
                    "seed": seed,
                    "input_wav": ref_noise_wav,
                    "init_noise": True,
                    "orig_mix": 0.0,
                    "layer": None,
                    "layer_schedule": None,
                    "target_class": "Synthesizer",
                    "channel": None,
                    "freq_scale": "linear",
                    "freq_cutoff": 8000.0,
                    "f0": "A2",
                    "speed": 1.0,
                    "phase_mode": pmode,
                    "phase_weight": pw,
                    "steps": steps,
                    "lr": 0.005,
                })

    if "classes" in suites and musical_wav is not None and musical_wav.exists():
        class_targets = ["Synthesizer", "Electric guitar", "Thunderstorm", "Drum"]
        for cls_name in class_targets:
            safe_cls = cls_name.lower().replace(" ", "_")
            jobs.append({
                "suite": "classes",
                "condition": f"class_morph_{safe_cls}",
                "label": f"Target:\n{cls_name}",
                "model_type": "cnn14",
                "seed": seeds[0],
                "input_wav": musical_wav,
                "init_noise": False,
                "orig_mix": 1.0,
                "layer": None,
                "layer_schedule": None,
                "target_class": cls_name,
                "channel": None,
                "freq_scale": "linear",
                "freq_cutoff": 8000.0,
                "f0": "A2",
                "speed": 1.0,
                "phase_mode": "original",
                "phase_weight": 0.5,
                "steps": steps,
                "lr": 0.005,
            })

    if "ducking" in suites and drum_wav is not None and drum_wav.exists():
        ducking_configs = [
            ("duck_cnn14_pw0", "CNN14 pw=0", "cnn14", "conv_block1", 0.0, 0.005),
            ("duck_cnn14_pw5", "CNN14 pw=5", "cnn14", "conv_block1", 5.0, 0.005),
            ("duck_wavegram_pw0", "Wavegram pw=0", "wavegram", "pre_block1", 0.0, 0.001),
            ("duck_wavegram_pw5", "Wavegram pw=5", "wavegram", "pre_block1", 5.0, 0.001),
        ]
        for cond, label, mtype, layer_arg, pw, lr in ducking_configs:
            jobs.append({
                "suite": "ducking",
                "condition": cond,
                "label": label,
                "model_type": mtype,
                "seed": seeds[0],
                "input_wav": drum_wav,
                "init_noise": False,
                "orig_mix": 1.0,
                "layer": layer_arg,
                "layer_schedule": None,
                "target_class": None,
                "channel": None,
                "freq_scale": "log",
                "freq_cutoff": None,
                "f0": "A2",
                "speed": -2.5,
                "phase_mode": "original",
                "phase_weight": pw,
                "steps": ducking_steps,
                "lr": lr,
            })

    return jobs


def run_jobs(
    jobs: List[Dict[str, Any]],
    out_dir: Path,
    device: torch.device,
    skip_existing: bool = True,
    figures_only: bool = False,
) -> List[Dict[str, Any]]:
    engine = None if figures_only else AudioDeliriumEngine(device=device)
    records: List[Dict[str, Any]] = []

    for i, job in enumerate(jobs, start=1):
        safe_cond = job["condition"].replace(":", "_").replace("/", "_")
        run_dir = out_dir / "runs" / job["suite"] / safe_cond / f"seed_{job['seed']}"
        wav_path = run_dir / "dreamed_audio.wav"

        if not figures_only:
            if skip_existing and wav_path.exists():
                print(f"[{i}/{len(jobs)}] Skipping existing: {run_dir}")
            else:
                print(f"\n[{i}/{len(jobs)}] Running {job['suite']} | {job['condition']} | seed={job['seed']}")
                set_seed(job["seed"])
                assert engine is not None
                engine.dream(
                    input_audio_path=job["input_wav"],
                    output_dir=run_dir,
                    target_class=job["target_class"],
                    layer=job["layer"],
                    layer_schedule=job["layer_schedule"],
                    channel=job["channel"],
                    model_type=job["model_type"],
                    speed=job["speed"],
                    freq_scale=job["freq_scale"],
                    f0=job["f0"],
                    freq_cutoff=job["freq_cutoff"],
                    phase_mode=job.get("phase_mode", "original"),
                    phase_weight=job["phase_weight"],
                    orig_mix=job["orig_mix"],
                    init_noise=job["init_noise"],
                    num_steps=job["steps"],
                    lr=job["lr"],
                    load_pretrained=True,
                )

        if wav_path.exists():
            desc = compute_audio_descriptors(wav_path)
            rec = {
                "suite": job["suite"],
                "condition": job["condition"],
                "label": job["label"],
                "model_type": job["model_type"],
                "seed": job["seed"],
                "wav_path": str(wav_path),
                **desc,
            }
            records.append(rec)

    # Compute PANNs embeddings once across all valid runs for diversity analysis
    if records:
        print("\nComputing PANNs embeddings for seed-diversity & timbre-space analysis...")
        embs, synth_probs = compute_panns_embeddings([Path(r["wav_path"]) for r in records], device=device)
        # Group by (suite, condition) to compute multi-seed embedding diversity
        cond_groups: Dict[Tuple[str, str], List[int]] = {}
        for idx, r in enumerate(records):
            r["synth_prob"] = float(synth_probs[idx])
            cond_groups.setdefault((r["suite"], r["condition"]), []).append(idx)
        for key, idxs in cond_groups.items():
            div = mean_pairwise_cosine_distance(embs[idxs])
            for idx in idxs:
                records[idx]["seed_embedding_diversity"] = div

    return records


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------

def _load_mono(wav_path: Path) -> Tuple[np.ndarray, int]:
    data, sr = load_audio(wav_path)
    return _to_mono_float(data), sr


def _compute_log_mel_db(
    x: np.ndarray,
    sr: int,
    n_mels: int = 80,
    n_fft: int = 2048,
    hop: int = 256,
    f_min: float = 50.0,
    f_max: float = 12000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes (n_mels, n_frames) log-mel spectrogram in dB and mel center frequencies."""
    f_max_eff = min(float(f_max), sr / 2.0 - 50.0)
    win = np.hanning(n_fft)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    nf = max(1, 1 + (len(x) - n_fft) // hop)
    frames = np.stack([x[i * hop : i * hop + n_fft] * win for i in range(nf)], axis=0)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # (nf, n_fft//2 + 1)
    fb = aF.melscale_fbanks(
        n_freqs=n_fft // 2 + 1,
        f_min=f_min,
        f_max=f_max_eff,
        n_mels=n_mels,
        sample_rate=sr,
        norm="slaney",
        mel_scale="slaney",
    ).numpy()
    mel = power @ fb  # (nf, n_mels)
    mel_db = 10.0 * np.log10(np.maximum(mel.T, 1e-10))
    # Approximate Slaney mel center freqs for readable y-axis ticks
    m_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    m_max = 2595.0 * np.log10(1.0 + f_max_eff / 700.0)
    mel_pts = np.linspace(m_min, m_max, n_mels)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    return mel_db, hz_pts


def _plot_logmel_panel(
    ax: plt.Axes,
    x: np.ndarray,
    sr: int,
    title: str = "",
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    n_mels: int = 80,
    hop: int = 256,
    f_max: float = 12000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    mel_db, hz_pts = _compute_log_mel_db(x, sr, n_mels=n_mels, hop=hop, f_max=f_max)
    dur = len(x) / sr
    vmin = float(np.percentile(mel_db, 5.0))
    vmax = float(np.percentile(mel_db, 99.5))
    if vmax <= vmin + 1e-3:
        vmax = vmin + 1.0
    ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, dur, 0.0, float(n_mels)],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    if title:
        ax.set_title(title, fontsize=9, fontweight="semibold", pad=4)
    tick_freqs = [100, 300, 1000, 3000, 8000]
    tick_pos = [float(np.argmin(np.abs(hz_pts - tf))) for tf in tick_freqs if tf < f_max]
    tick_lbl = ["100", "300", "1k", "3k", "8k"][: len(tick_pos)]
    ax.set_yticks(tick_pos)
    if show_ylabel:
        ax.set_yticklabels(tick_lbl, fontsize=7)
        ax.set_ylabel("Freq (Hz)", fontsize=8)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    else:
        ax.set_xticklabels([])
    return mel_db, hz_pts


def _plot_ssm_panel(
    ax: plt.Axes,
    mel_db: np.ndarray,
    dur: float,
    title: str = "",
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    # Subsample to <=180 frames for crisp, fast recurrence plots
    t_frames = mel_db.shape[1]
    if t_frames > 180:
        idx = np.linspace(0, t_frames - 1, 180, dtype=int)
        m = mel_db[:, idx]
    else:
        m = mel_db
    # Standardize each frequency band across time so temporal transitions stand out
    m_z = m - m.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(m_z, axis=0, keepdims=True) + 1e-8
    m_unit = m_z / norms
    ssm = m_unit.T @ m_unit
    ax.imshow(
        ssm,
        origin="lower",
        aspect="equal",
        extent=[0.0, dur, 0.0, dur],
        cmap="RdBu_r",
        vmin=-0.8,
        vmax=0.8,
    )
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="semibold", pad=3)
    if show_ylabel:
        ax.set_ylabel("Time (s)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    else:
        ax.set_xticklabels([])


def _plot_mps_panel(
    ax: plt.Axes,
    mel_db: np.ndarray,
    sr: int,
    hop: int = 256,
    title: str = "",
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    max_temp_hz: float = 30.0,
) -> None:
    """2D Modulation Power Spectrum (Temporal Modulation Hz vs Spectral Modulation cyc/mel-band)."""
    m_centered = mel_db - np.mean(mel_db)
    n_mels, n_frames = m_centered.shape
    mps = np.abs(np.fft.fftshift(np.fft.fft2(m_centered))) ** 2
    mps_db = 10.0 * np.log10(mps + 1e-8)

    frame_rate = sr / float(hop)
    temp_freqs = np.fft.fftshift(np.fft.fftfreq(n_frames, d=1.0 / frame_rate))
    # Express spectral modulation in cycles per octave (~13.5 mel bands per octave on 80-band 50-12k)
    bands_per_oct = n_mels / np.log2(12000.0 / 50.0)
    spec_freqs = np.fft.fftshift(np.fft.fftfreq(n_mels, d=1.0 / bands_per_oct))

    t_mask = np.abs(temp_freqs) <= max_temp_hz
    s_mask = (spec_freqs >= 0.0) & (spec_freqs <= 3.5)
    sub = mps_db[np.ix_(s_mask, t_mask)]
    vmin = float(np.percentile(sub, 15.0))
    vmax = float(np.percentile(sub, 99.5))
    ax.imshow(
        sub,
        origin="lower",
        aspect="auto",
        extent=[temp_freqs[t_mask][0], temp_freqs[t_mask][-1], spec_freqs[s_mask][0], spec_freqs[s_mask][-1]],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="semibold", pad=3)
    if show_ylabel:
        ax.set_ylabel("Spec. Mod (cyc/oct)", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("Temp. Mod (Hz)", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    else:
        ax.set_xticklabels([])


def _plot_phase_attractor(
    ax: plt.Axes,
    x: np.ndarray,
    sr: int,
    delay_samples: int = 8,
    window_ms: float = 40.0,
    title: str = "",
    show_ylabel: bool = True,
    show_xlabel: bool = True,
) -> None:
    """Plots a 40 ms 2D Takens delay-embedding trajectory x[n] vs x[n + tau]."""
    win_samp = min(len(x) - delay_samples - 1, int(window_ms * 1e-3 * sr))
    if win_samp <= 10:
        return
    # Center on the highest-energy 40 ms window
    hop_s = max(1, win_samp // 4)
    best_i, best_e = 0, -1.0
    for start in range(0, max(1, len(x) - win_samp - delay_samples), hop_s):
        e = float(np.mean(x[start : start + win_samp] ** 2))
        if e > best_e:
            best_e = e
            best_i = start
    seg = x[best_i : best_i + win_samp + delay_samples]
    peak = float(np.max(np.abs(seg)) + 1e-8)
    seg = seg / peak
    x0 = seg[:-delay_samples]
    x1 = seg[delay_samples:]
    # Color trajectory over time for readability
    n_pts = len(x0)
    t_norm = np.linspace(0.0, 1.0, n_pts)
    ax.plot(x0, x1, color="#555555", lw=0.45, alpha=0.45)
    ax.scatter(x0, x1, c=t_norm, cmap="plasma", s=3.5, alpha=0.85, linewidths=0)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="semibold", pad=3)
    if show_ylabel:
        ax.set_ylabel("x[n + tau]", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=6.5)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("x[n]", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.5)
    else:
        ax.set_xticklabels([])


def _plot_spec_and_psd(
    ax_spec: plt.Axes,
    ax_psd: Optional[plt.Axes],
    wav_path: Path,
    title: str,
    max_freq: float = 12000.0,
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    inset_waveform: bool = False,
) -> None:
    x, sr = _load_mono(wav_path)
    with np.errstate(divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ax_spec.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="inferno")
    ax_spec.set_ylim(0, min(sr / 2, max_freq))
    ax_spec.set_title(title, fontsize=9.5, fontweight="semibold", pad=4)
    if show_ylabel:
        ax_spec.set_ylabel("Freq (kHz)", fontsize=8)
        yticks = ax_spec.get_yticks()
        ax_spec.set_yticks(yticks)
        ax_spec.set_yticklabels([f"{y/1000:.0f}" for y in yticks], fontsize=7)
    else:
        ax_spec.set_yticklabels([])
    if show_xlabel:
        ax_spec.set_xlabel("Time (s)", fontsize=8)
        ax_spec.tick_params(axis="x", labelsize=7)
    else:
        ax_spec.set_xticklabels([])

    if inset_waveform:
        ax_in = ax_spec.inset_axes([0.52, 0.65, 0.45, 0.30])
        n_samp = min(len(x), int(0.025 * sr))
        mid = len(x) // 2
        seg = x[mid : mid + n_samp]
        t_ms = np.linspace(0, 1000.0 * len(seg) / sr, len(seg))
        ax_in.plot(t_ms, seg, color="#00e5ff", lw=0.7)
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.set_facecolor((0, 0, 0, 0.65))
        for sp in ax_in.spines.values():
            sp.set_edgecolor("#ffffff")
            sp.set_linewidth(0.6)
        ax_in.set_title("25 ms wave", fontsize=6.5, color="white", pad=1)

    if ax_psd is not None:
        freqs, psd = signal.welch(x, fs=sr, nperseg=2048)
        psd_db = 10.0 * np.log10(psd + 1e-12)
        mask = freqs <= min(sr / 2, max_freq)
        ax_psd.plot(psd_db[mask], freqs[mask], color="#1f77b4", lw=1.0)
        ax_psd.fill_betweenx(freqs[mask], psd_db[mask].min(), psd_db[mask], color="#1f77b4", alpha=0.2)
        ax_psd.set_ylim(0, min(sr / 2, max_freq))
        ax_psd.set_yticklabels([])
        ax_psd.set_xlabel("dB", fontsize=7)
        ax_psd.tick_params(axis="x", labelsize=6.5)
        ax_psd.grid(True, alpha=0.25)


def _aggregate_metric_stats(
    rows: List[Dict[str, Any]],
    metric_keys: List[str],
    round_digits: Optional[int] = None,
) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for mk in metric_keys:
        vals = [float(r[mk]) for r in rows]
        mean_val = float(np.mean(vals))
        std_val = float(np.std(vals))
        if round_digits is not None:
            mean_val = round(mean_val, round_digits)
            std_val = round(std_val, round_digits)
        agg[f"{mk}_mean"] = mean_val
        agg[f"{mk}_std"] = std_val
    return agg


def _group_stats(records: List[Dict[str, Any]], suite: str, order: List[str]) -> List[Dict[str, Any]]:
    by_cond: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        if r["suite"] == suite:
            by_cond.setdefault(r["condition"], []).append(r)

    stats = []
    for cond in order:
        rows = by_cond.get(cond, [])
        if not rows:
            continue
        metric_keys = [
            k for k, v in rows[0].items()
            if isinstance(v, (int, float)) and k not in ("seed",)
        ]
        stats.append({
            "condition": cond,
            "label": rows[0]["label"],
            "n_seeds": len(rows),
            "rep_wav": rows[0]["wav_path"],
            **_aggregate_metric_stats(rows, metric_keys),
        })
    return stats


def make_fig1_layer_atlas(
    records: List[Dict[str, Any]],
    model_type: str,
    layers: List[str],
    out_path: Path,
) -> Optional[Path]:
    order = [f"{model_type}:{ly}" for ly in layers]
    stats = _group_stats(records, "layers", order)
    if not stats:
        return None

    n = len(stats)
    ncols = min(4, n)
    nrows_spec = int(np.ceil(n / ncols))

    fig = plt.figure(figsize=(3.5 * ncols, 2.5 * nrows_spec + 3.0), dpi=200)
    outer = GridSpec(2, 1, height_ratios=[2.5 * nrows_spec, 2.6], hspace=0.35, figure=fig)

    # Top: Spectrogram + docked PSD per layer
    top_gs = outer[0].subgridspec(nrows_spec, ncols, wspace=0.22, hspace=0.35)
    for idx, st in enumerate(stats):
        r, c = divmod(idx, ncols)
        cell_gs = top_gs[r, c].subgridspec(1, 2, width_ratios=[3.2, 1.0], wspace=0.06)
        ax_s = fig.add_subplot(cell_gs[0, 0])
        ax_p = fig.add_subplot(cell_gs[0, 1])
        is_1d = st["label"].startswith("pre_") and st["label"] != "pre_block4"
        _plot_spec_and_psd(
            ax_s,
            ax_p,
            Path(st["rep_wav"]),
            title=st["label"],
            show_ylabel=(c == 0),
            show_xlabel=(r == nrows_spec - 1),
            inset_waveform=is_1d,
        )

    # Bottom: 3 quantitative trend panels across layer depth
    bot_gs = outer[1].subgridspec(1, 3, wspace=0.32)
    x_idx = np.arange(len(stats))
    x_labels = [s["label"] for s in stats]

    # Panel A: Spectral Centroid
    ax1 = fig.add_subplot(bot_gs[0, 0])
    y1 = [s["centroid_hz_mean"] for s in stats]
    e1 = [s["centroid_hz_std"] for s in stats]
    ax1.errorbar(x_idx, y1, yerr=e1, marker="o", capsize=3, color="#1f77b4", lw=1.6)
    ax1.set_title("Spectral Centroid Across Depth", fontsize=9.5, fontweight="semibold")
    ax1.set_ylabel("Hz", fontsize=8)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=7.5)
    ax1.grid(True, alpha=0.3)

    # Panel B: Spectral Flatness & Temporal Non-Stationarity
    ax2 = fig.add_subplot(bot_gs[0, 1])
    y2a = [s["flatness_mean"] for s in stats]
    e2a = [s["flatness_std"] for s in stats]
    y2b = [s["temporal_nonstationarity_mean"] for s in stats]
    e2b = [s["temporal_nonstationarity_std"] for s in stats]
    ax2.errorbar(x_idx, y2a, yerr=e2a, marker="s", capsize=3, color="#d62728", lw=1.5, label="Spectral Flatness")
    ax2.errorbar(x_idx, y2b, yerr=e2b, marker="^", capsize=3, color="#2ca02c", lw=1.5, label="Temporal Contrast")
    ax2.set_title("Tonality vs. Temporal Contrast", fontsize=9.5, fontweight="semibold")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=7.5)
    ax2.legend(fontsize=7.5, frameon=True)
    ax2.grid(True, alpha=0.3)

    # Panel C: Modulation Band Balance (<4 Hz vs >20 Hz)
    ax3 = fig.add_subplot(bot_gs[0, 2])
    y3_slow = [s["mod_slow_ratio_mean"] for s in stats]
    e3_slow = [s["mod_slow_ratio_std"] for s in stats]
    y3_fast = [s["mod_fast_ratio_mean"] for s in stats]
    e3_fast = [s["mod_fast_ratio_std"] for s in stats]
    ax3.errorbar(x_idx, y3_slow, yerr=e3_slow, marker="o", capsize=3, color="#9467bd", lw=1.6, label="Slow (<4 Hz)")
    ax3.errorbar(x_idx, y3_fast, yerr=e3_fast, marker="d", capsize=3, color="#ff7f0e", lw=1.6, label="Fast (>20 Hz)")
    ax3.set_title("Envelope Modulation Bands", fontsize=9.5, fontweight="semibold")
    ax3.set_ylabel("Energy Fraction", fontsize=8)
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=7.5)
    ax3.legend(fontsize=7.5, frameon=True)
    ax3.grid(True, alpha=0.3)

    model_title = "Wavegram-CNN14" if model_type == "wavegram" else "PANNs CNN14"
    fig.suptitle(f"White-Noise Layer-Wise Receptive Field Atlas ({model_title})", fontsize=12, fontweight="bold", y=0.99)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2_channel_specialization(
    records: List[Dict[str, Any]],
    out_path: Path,
    num_exemplars: int = 6,
) -> Optional[Path]:
    ch_rows = [r for r in records if r["suite"] == "channels"]
    if not ch_rows:
        return None

    # Pick maximally diverse exemplars in standardized (flatness, centroid_hz, temporal_nonstationarity) space
    feats = np.array([
        [r["flatness"], r["centroid_hz"], r["temporal_nonstationarity"]]
        for r in ch_rows
    ], dtype=np.float64)
    feats_z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)

    selected_idxs: List[int] = [int(np.argmin(feats_z[:, 0]))]  # Most tonal channel first
    while len(selected_idxs) < min(num_exemplars, len(ch_rows)):
        dists = np.min(
            np.linalg.norm(feats_z[:, None, :] - feats_z[selected_idxs][None, :, :], axis=2),
            axis=1,
        )
        dists[selected_idxs] = -1.0
        selected_idxs.append(int(np.argmax(dists)))

    fig = plt.figure(figsize=(13.5, 6.2), dpi=200)
    gs = GridSpec(2, 4, width_ratios=[1.0, 1.0, 1.0, 1.35], wspace=0.28, hspace=0.38, figure=fig)

    # Left 3x2: 6 contrasting channel spectrograms
    for i, idx in enumerate(selected_idxs):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c])
        row = ch_rows[idx]
        title = f"{row['label']} (Cent: {row['centroid_hz']:.0f} Hz, Flat: {row['flatness']:.2f})"
        _plot_spec_and_psd(
            ax,
            None,
            Path(row["wav_path"]),
            title=title,
            show_ylabel=(c == 0),
            show_xlabel=(r == 1),
        )

    # Right spanning 2 rows: 2D Timbral Descriptor Scatter of all evaluated channels
    ax_sc = fig.add_subplot(gs[:, 3])
    xs = [r["flatness"] for r in ch_rows]
    ys = [r["centroid_hz"] for r in ch_rows]
    cs = [r["temporal_nonstationarity"] for r in ch_rows]
    sc = ax_sc.scatter(xs, ys, c=cs, cmap="viridis", s=55, alpha=0.85, edgecolors="k", linewidths=0.5)
    cbar = fig.colorbar(sc, ax=ax_sc, pad=0.02)
    cbar.set_label("Temporal Non-Stationarity", fontsize=8)

    for idx in selected_idxs:
        row = ch_rows[idx]
        ax_sc.scatter(
            [row["flatness"]],
            [row["centroid_hz"]],
            s=130,
            facecolors="none",
            edgecolors="#d62728",
            linewidths=1.8,
        )
        ax_sc.annotate(
            row["label"],
            (row["flatness"], row["centroid_hz"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8,
            fontweight="bold",
            color="#d62728",
        )

    ax_sc.set_title("Channel Feature-Space Distribution", fontsize=10, fontweight="semibold")
    ax_sc.set_xlabel("Spectral Flatness (0=Tonal, 1=Noise)", fontsize=8.5)
    ax_sc.set_ylabel("Spectral Centroid (Hz)", fontsize=8.5)
    ax_sc.margins(x=0.22, y=0.12)
    ax_sc.grid(True, alpha=0.3)

    fig.suptitle("Single-Layer Channel Specialization on White Noise", fontsize=12, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_layer_scheduling(
    records: List[Dict[str, Any]],
    out_path: Path,
    suite: str = "schedules",
    cond_prefix: str = "",
    title_suffix: str = "",
) -> Optional[Path]:
    order = [
        f"{cond_prefix}cnn14_single_fine",
        f"{cond_prefix}cnn14_single_coarse",
        f"{cond_prefix}cnn14_fine_to_coarse",
        f"{cond_prefix}cnn14_coarse_to_fine",
    ]
    stats = _group_stats(records, suite, order)
    if not stats:
        return None

    # Include wavegram coarse-to-fine in bottom metric comparison if present
    wg_stats = _group_stats(records, suite, [f"{cond_prefix}wavegram_coarse_to_fine"])
    all_metric_stats = stats + wg_stats

    n_cols = len(stats)
    fig = plt.figure(figsize=(3.5 * n_cols, 7.6), dpi=200)
    gs = GridSpec(3, n_cols, height_ratios=[2.2, 1.0, 1.8], hspace=0.40, wspace=0.25, figure=fig)

    # Row 1 & Row 2: Spectrogram + Temporal RMS Envelope
    for c, st in enumerate(stats):
        ax_spec = fig.add_subplot(gs[0, c])
        _plot_spec_and_psd(
            ax_spec,
            None,
            Path(st["rep_wav"]),
            title=st["label"],
            show_ylabel=(c == 0),
            show_xlabel=False,
        )

        ax_env = fig.add_subplot(gs[1, c])
        x, sr = _load_mono(Path(st["rep_wav"]))
        hop = 512
        n_fft = 1024
        nf = max(1, 1 + (len(x) - n_fft) // hop)
        rms_env = np.array([
            np.sqrt(np.mean(x[i * hop : i * hop + n_fft] ** 2) + 1e-12)
            for i in range(nf)
        ])
        t_env = np.linspace(0, len(x) / sr, len(rms_env))
        ax_env.plot(t_env, rms_env, color="#d62728", lw=1.0)
        ax_env.fill_between(t_env, 0, rms_env, color="#d62728", alpha=0.2)
        ax_env.set_xlim(0, len(x) / sr)
        ax_env.set_ylim(0, max(0.05, rms_env.max() * 1.15))
        ax_env.set_xlabel("Time (s)", fontsize=8)
        if c == 0:
            ax_env.set_ylabel("RMS Env", fontsize=8)
        else:
            ax_env.set_yticklabels([])
        ax_env.tick_params(labelsize=7)
        ax_env.grid(True, alpha=0.25)

    # Row 3: Quantitative Diversity & Non-Stationarity Bar Charts (spanning across columns)
    bot_gs = gs[2, :].subgridspec(1, 3, wspace=0.32)
    x_pos = np.arange(len(all_metric_stats))
    short_labels = [s["label"].replace("\n", " ") for s in all_metric_stats]
    colors = ["#7f7f7f", "#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"][: len(all_metric_stats)]

    panels = [
        ("temporal_nonstationarity", "Temporal Non-Stationarity\n(Within-Clip Frame Contrast)"),
        ("env_cv", "Envelope Variation\n(RMS Coeff. of Variation)"),
        ("seed_embedding_diversity", "Multi-Seed Diversity\n(PANNs Embedding Cosine Dist.)"),
    ]
    for p_idx, (metric_key, p_title) in enumerate(panels):
        ax_b = fig.add_subplot(bot_gs[0, p_idx])
        means = [s[f"{metric_key}_mean"] for s in all_metric_stats]
        stds = [s[f"{metric_key}_std"] for s in all_metric_stats]
        ax_b.bar(x_pos, means, yerr=stds, capsize=3, color=colors, alpha=0.88, edgecolor="k", linewidth=0.6)
        ax_b.set_title(p_title, fontsize=9, fontweight="semibold")
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=7)
        ax_b.tick_params(axis="y", labelsize=7.5)
        ax_b.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        f"Layer Scheduling Comparison: Coarse-to-Fine vs. Single-Layer & Fine-to-Coarse{title_suffix}",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_ablations(
    records: List[Dict[str, Any]],
    out_path: Path,
    include_freq_scale: bool = True,
) -> Optional[Path]:
    ab_rows = [r for r in records if r["suite"] == "ablations"]
    if not ab_rows:
        return None

    n_rows = 3 if include_freq_scale else 2
    fig = plt.figure(figsize=(13.5, 3.0 * n_rows), dpi=200)
    gs = GridSpec(n_rows, 3, hspace=0.45, wspace=0.28, figure=fig)

    # Row 0: Architecture Comparison (CNN14 vs Wavegram + metrics)
    arch_stats = _group_stats(records, "ablations", ["arch_cnn14", "arch_wavegram"])
    if len(arch_stats) == 2:
        for idx, st in enumerate(arch_stats):
            ax = fig.add_subplot(gs[0, idx])
            x, sr = _load_mono(Path(st["rep_wav"]))
            _plot_logmel_panel(
                ax, x, sr, title=st["label"],
                show_ylabel=(idx == 0), show_xlabel=True, f_max=12000.0,
            )
        ax_m = fig.add_subplot(gs[0, 2])
        x_p = np.arange(2)
        width = 0.35
        hf_vals = [s["hf_ratio_6k_mean"] for s in arch_stats]
        hf_stds = [s["hf_ratio_6k_std"] for s in arch_stats]
        ph_vals = [s["phase_error_mean"] for s in arch_stats]
        ph_stds = [s["phase_error_std"] for s in arch_stats]
        ax_m.bar(
            x_p - width / 2, hf_vals, width, yerr=hf_stds, capsize=3,
            label="HF Ratio (>6 kHz)", color="#d62728", alpha=0.85,
        )
        ax_m.bar(
            x_p + width / 2, ph_vals, width, yerr=ph_stds, capsize=3,
            label="Phase Flutter Error", color="#1f77b4", alpha=0.85,
        )
        ax_m.set_xticks(x_p)
        ax_m.set_xticklabels([s["label"] for s in arch_stats], fontsize=8)
        ax_m.set_title("Backbone Artifact Comparison", fontsize=9.5, fontweight="semibold")
        ax_m.legend(fontsize=7.5)
        ax_m.grid(True, axis="y", alpha=0.3)

    # Optional Row 1: Spectral Conditioning PSD Overlay + Harmonic Ratio
    if include_freq_scale:
        scale_stats = _group_stats(records, "ablations", ["scale_linear", "scale_log", "scale_harmonic"])
        if scale_stats:
            ax_psd = fig.add_subplot(gs[1, :2])
            palette = {"scale_linear": "#1f77b4", "scale_log": "#ff7f0e", "scale_harmonic": "#2ca02c"}
            for st in scale_stats:
                x, sr = _load_mono(Path(st["rep_wav"]))
                freqs, psd = signal.welch(x, fs=sr, nperseg=4096)
                psd_db = 10.0 * np.log10(psd + 1e-12)
                mask = freqs <= 6000.0
                ax_psd.plot(freqs[mask], psd_db[mask], label=st["label"], color=palette.get(st["condition"], "k"), lw=1.4)
            for k in range(1, 15):
                ax_psd.axvline(k * 110.0, color="#2ca02c", ls=":", lw=0.7, alpha=0.45)
            ax_psd.set_title("Frequency Conditioning PSD (Dotted lines = k * 110 Hz harmonics)", fontsize=9.5, fontweight="semibold")
            ax_psd.set_xlabel("Frequency (Hz)", fontsize=8)
            ax_psd.set_ylabel("Power Spectral Density (dB)", fontsize=8)
            ax_psd.legend(fontsize=8)
            ax_psd.grid(True, alpha=0.25)

            ax_h = fig.add_subplot(gs[1, 2])
            xp = np.arange(len(scale_stats))
            vals = [s["harmonic_ratio_a2_mean"] for s in scale_stats]
            stds = [s["harmonic_ratio_a2_std"] for s in scale_stats]
            ax_h.bar(xp, vals, yerr=stds, capsize=3, color=[palette.get(s["condition"], "gray") for s in scale_stats], alpha=0.85)
            ax_h.set_xticks(xp)
            ax_h.set_xticklabels([s["label"].replace("Scale: ", "") for s in scale_stats], fontsize=8)
            ax_h.set_title("A2 Harmonic Energy Fraction", fontsize=9.5, fontweight="semibold")
            ax_h.grid(True, axis="y", alpha=0.3)

    # Bottom Row: Varispeed Time Pyramids (0.5x vs 1.0x vs 2.0x)
    speed_row = 2 if include_freq_scale else 1
    spd_stats = _group_stats(records, "ablations", ["speed_0.5", "speed_1.0", "speed_2.0"])
    for idx, st in enumerate(spd_stats):
        ax = fig.add_subplot(gs[speed_row, idx])
        x, sr = _load_mono(Path(st["rep_wav"]))
        _plot_logmel_panel(
            ax, x, sr,
            title=f"{st['label']} | Slow Mod: {st['mod_slow_ratio_mean']:.2f}",
            show_ylabel=(idx == 0), show_xlabel=True, f_max=12000.0,
        )

    fig.suptitle("Synthesis Control & Artifact Ablations (White-Noise Seed)", fontsize=12, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig_portrait_layers(
    records: List[Dict[str, Any]],
    out_path: Path,
    log_mel_only: bool = False,
) -> Optional[Path]:
    """
    Acoustic Complexity Portrait across contrasting network depths & coarse-to-fine schedule:
      Row 1: Log-Mel Spectrogram (50 Hz - 12 kHz)
      Row 2: Self-Similarity Matrix (SSM) [omitted when log_mel_only=True]
      Row 3: 2D Modulation Power Spectrum (MPS) [omitted when log_mel_only=True]
      Row 4: 40 ms Phase-Space Delay Attractor x[n] vs x[n + tau] [omitted when log_mel_only=True]
    """
    candidates = [
        ("layers", "wavegram:pre_block1", "WG 1D Frontend\n(pre_block1)"),
        ("layers", "wavegram:conv_block4", "WG Deep 2D\n(conv_block4)"),
        ("layers", "wavegram:class", "WG Semantic\n(Synthesizer)"),
        ("layers", "cnn14:conv_block1", "CNN14 Fine\n(conv_block1)"),
        ("schedules", "cnn14_coarse_to_fine", "CNN14 Coarse->Fine\n(block6 -> block1)"),
    ]
    cols: List[Tuple[str, Path]] = []
    for suite_name, cond_name, disp_label in candidates:
        matches = [r for r in records if r["suite"] == suite_name and r["condition"] == cond_name]
        if matches:
            cols.append((disp_label, Path(matches[0]["wav_path"])))
    if len(cols) < 2:
        return None

    n_cols = len(cols)
    if log_mel_only:
        fig = plt.figure(figsize=(3.0 * n_cols, 3.8), dpi=200)
        gs = GridSpec(1, n_cols, wspace=0.20, top=0.75, bottom=0.14, figure=fig)
    else:
        fig = plt.figure(figsize=(3.1 * n_cols, 10.2), dpi=200)
        gs = GridSpec(4, n_cols, height_ratios=[1.2, 1.15, 1.0, 1.05], hspace=0.38, wspace=0.22, figure=fig)

    for c, (label, wav_p) in enumerate(cols):
        x, sr = _load_mono(wav_p)
        dur = len(x) / sr

        ax_mel = fig.add_subplot(gs[0, c])
        mel_db, _ = _plot_logmel_panel(
            ax_mel, x, sr, title=label, show_ylabel=(c == 0), show_xlabel=True, f_max=12000.0
        )
        if log_mel_only:
            ax_mel.set_box_aspect(1.0)

        if not log_mel_only:
            ax_ssm = fig.add_subplot(gs[1, c])
            _plot_ssm_panel(
                ax_ssm, mel_db, dur=dur,
                title="Self-Similarity (SSM)" if c == 0 else "",
                show_ylabel=(c == 0), show_xlabel=True,
            )

            ax_mps = fig.add_subplot(gs[2, c])
            _plot_mps_panel(
                ax_mps, mel_db, sr=sr, hop=256,
                title="Modulation Spectrum" if c == 0 else "",
                show_ylabel=(c == 0), show_xlabel=True,
            )

            ax_ph = fig.add_subplot(gs[3, c])
            _plot_phase_attractor(
                ax_ph, x, sr=sr, delay_samples=8, window_ms=40.0,
                title="40 ms Phase Attractor" if c == 0 else "",
                show_ylabel=(c == 0), show_xlabel=True,
            )

    title_txt = (
        "Log-Mel Spectrograms Across Network Depth & Coarse-to-Fine Scheduling"
        if log_mel_only
        else "Acoustic Complexity Portrait Across Network Depth & Coarse-to-Fine Scheduling"
    )
    fig.suptitle(
        title_txt,
        fontsize=12.5, fontweight="bold", y=0.97 if log_mel_only else 0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig_portrait_channels(
    records: List[Dict[str, Any]],
    out_path: Path,
    num_exemplars: int = 4,
) -> Optional[Path]:
    """
    Channel specialization portrait showing Log-Mel, Modulation Power Spectrum,
    and Phase Attractor for 4 contrasting channels alongside the full channel scatter.
    """
    ch_rows = [r for r in records if r["suite"] == "channels"]
    if len(ch_rows) < 2:
        return None

    feats = np.array([
        [r["flatness"], r["centroid_hz"], r["temporal_nonstationarity"]]
        for r in ch_rows
    ], dtype=np.float64)
    feats_z = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-8)

    selected_idxs: List[int] = [int(np.argmin(feats_z[:, 0]))]
    while len(selected_idxs) < min(num_exemplars, len(ch_rows)):
        dists = np.min(
            np.linalg.norm(feats_z[:, None, :] - feats_z[selected_idxs][None, :, :], axis=2),
            axis=1,
        )
        dists[selected_idxs] = -1.0
        selected_idxs.append(int(np.argmax(dists)))

    n_ex = len(selected_idxs)
    fig = plt.figure(figsize=(3.0 * n_ex + 4.2, 8.2), dpi=200)
    gs = GridSpec(
        3, n_ex + 1,
        width_ratios=[1.0] * n_ex + [1.5],
        height_ratios=[1.2, 1.0, 1.05],
        hspace=0.38, wspace=0.38, figure=fig,
    )

    for c, idx in enumerate(selected_idxs):
        row = ch_rows[idx]
        x, sr = _load_mono(Path(row["wav_path"]))

        ax_mel = fig.add_subplot(gs[0, c])
        mel_db, _ = _plot_logmel_panel(
            ax_mel, x, sr,
            title=f"{row['label']} (Cent: {row['centroid_hz']:.0f} Hz)",
            show_ylabel=(c == 0), show_xlabel=True,
        )

        ax_mps = fig.add_subplot(gs[1, c])
        _plot_mps_panel(
            ax_mps, mel_db, sr=sr, hop=256,
            title="Modulation Spectrum" if c == 0 else "",
            show_ylabel=(c == 0), show_xlabel=True,
        )

        ax_ph = fig.add_subplot(gs[2, c])
        _plot_phase_attractor(
            ax_ph, x, sr=sr, delay_samples=8, window_ms=40.0,
            title="40 ms Phase Attractor" if c == 0 else "",
            show_ylabel=(c == 0), show_xlabel=True,
        )

    ax_sc = fig.add_subplot(gs[:, n_ex])
    xs = [r["flatness"] for r in ch_rows]
    ys = [r["centroid_hz"] for r in ch_rows]
    cs = [r["temporal_nonstationarity"] for r in ch_rows]
    sc = ax_sc.scatter(xs, ys, c=cs, cmap="viridis", s=60, alpha=0.88, edgecolors="k", linewidths=0.5)
    cbar = fig.colorbar(sc, ax=ax_sc, pad=0.03)
    cbar.set_label("Temporal Non-Stationarity", fontsize=8)

    for idx in selected_idxs:
        row = ch_rows[idx]
        ax_sc.scatter([row["flatness"]], [row["centroid_hz"]], s=140, facecolors="none", edgecolors="#d62728", linewidths=1.8)
        ax_sc.annotate(
            row["label"], (row["flatness"], row["centroid_hz"]),
            textcoords="offset points", xytext=(6, 4),
            fontsize=8, fontweight="bold", color="#d62728",
        )
    ax_sc.set_title("Channel Feature-Space Distribution", fontsize=9.5, fontweight="semibold")
    ax_sc.set_xlabel("Spectral Flatness (0=Tonal, 1=Noise)", fontsize=8.5)
    ax_sc.set_ylabel("Spectral Centroid (Hz)", fontsize=8.5)
    ax_sc.margins(x=0.22, y=0.12)
    ax_sc.grid(True, alpha=0.3)

    fig.suptitle("Individual Feature-Channel Portraits (Wavegram conv_block3)", fontsize=12, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig_portrait_musical(
    records: List[Dict[str, Any]],
    musical_wav: Optional[Path],
    out_path: Path,
) -> Optional[Path]:
    """
    Musical-source transformation portrait (Original vs Single Fine vs Single Coarse vs Coarse->Fine):
      Row 1: Log-Mel Spectrogram
      Row 2: Residual Spectral Gain (Dreamed - Original dB)
      Row 3: Self-Similarity Matrix (SSM)
    """
    if musical_wav is None or not musical_wav.exists():
        return None
    sched_order = [
        ("musical_cnn14_single_fine", "Single Fine\n(conv_block1)"),
        ("musical_cnn14_single_coarse", "Single Coarse\n(conv_block6)"),
        ("musical_cnn14_coarse_to_fine", "Coarse -> Fine\n(block6 -> block1)"),
    ]
    items: List[Tuple[str, Path]] = [("Original Source\n(Piano Excerpt)", musical_wav)]
    for cond, disp in sched_order:
        matches = [r for r in records if r["suite"] == "schedules_musical" and r["condition"] == cond]
        if matches:
            items.append((disp, Path(matches[0]["wav_path"])))
    if len(items) < 2:
        return None

    x_orig, sr_orig = _load_mono(musical_wav)
    mel_orig_db, hz_pts = _compute_log_mel_db(x_orig, sr_orig, n_mels=80, hop=256, f_max=10000.0)

    n_cols = len(items)
    fig = plt.figure(figsize=(3.4 * n_cols, 7.8), dpi=200)
    gs = GridSpec(3, n_cols, height_ratios=[1.2, 1.15, 1.15], hspace=0.38, wspace=0.22, figure=fig)

    tick_freqs = [100, 300, 1000, 3000, 8000]
    tick_pos = [float(np.argmin(np.abs(hz_pts - tf))) for tf in tick_freqs if tf < 10000.0]
    tick_lbl = ["100", "300", "1k", "3k", "8k"][: len(tick_pos)]

    for c, (label, wav_p) in enumerate(items):
        x, sr = _load_mono(wav_p)
        dur = len(x) / sr

        ax_mel = fig.add_subplot(gs[0, c])
        mel_db, _ = _plot_logmel_panel(
            ax_mel, x, sr, title=label, show_ylabel=(c == 0), show_xlabel=False, f_max=10000.0
        )

        ax_diff = fig.add_subplot(gs[1, c])
        min_t = min(mel_db.shape[1], mel_orig_db.shape[1])
        diff_db = mel_db[:, :min_t] - mel_orig_db[:, :min_t]
        ax_diff.imshow(
            diff_db, origin="lower", aspect="auto",
            extent=[0.0, dur, 0.0, float(mel_db.shape[0])],
            cmap="RdBu_r", vmin=-18.0, vmax=18.0,
        )
        ax_diff.set_yticks(tick_pos)
        if c == 0:
            ax_diff.set_yticklabels(tick_lbl, fontsize=7)
            ax_diff.set_ylabel("Freq (Hz)", fontsize=8)
            ax_diff.set_title("Residual Delta (0 dB)", fontsize=8.5, fontweight="semibold", pad=3)
        else:
            ax_diff.set_yticklabels([])
            ax_diff.set_title("Dreamed - Original (dB)", fontsize=8.5, fontweight="semibold", pad=3)
        ax_diff.set_xticklabels([])

        ax_ssm = fig.add_subplot(gs[2, c])
        _plot_ssm_panel(
            ax_ssm, mel_db, dur=dur,
            title="Self-Similarity (SSM)" if c == 0 else "",
            show_ylabel=(c == 0), show_xlabel=True,
        )

    fig.suptitle(
        "Musical Source Transformation: Spectral Residual & Structural Recurrence",
        fontsize=12, fontweight="bold", y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_phase_accel_panel(
    ax: plt.Axes,
    x: np.ndarray,
    sr: int,
    title: str = "",
    show_ylabel: bool = True,
    show_xlabel: bool = True,
    max_freq: float = 8000.0,
) -> None:
    """
    Plots second-order STFT phase dispersion |Delta^2 phi(t, f)| in radians [0, pi],
    weighted softly by frame magnitude so quiet background bins stay dark while active
    phase-incoherent regions glow bright.
    """
    n_fft, hop = 1024, 320
    if len(x) < n_fft + 2 * hop:
        return
    win = np.hanning(n_fft)
    nf = 1 + (len(x) - n_fft) // hop
    frames = np.stack([x[i * hop : i * hop + n_fft] * win for i in range(nf)], axis=0)
    stft = np.fft.rfft(frames, axis=1)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_mask = freqs <= min(sr / 2.0, max_freq)
    stft = stft[:, f_mask]

    p = stft[1:] * np.conj(stft[:-1])
    acc = p[1:] * np.conj(p[:-1])
    dphi = np.abs(np.angle(acc))  # (nf-2, F) in [0, pi]
    mag = np.abs(stft[2:])
    # Attenuate silent bins (< -35 dB relative to peak) so noise floor doesn't obscure active tones
    mag_norm = np.clip(mag / (np.percentile(mag, 99.5) + 1e-8), 0.0, 1.0)
    vis = dphi * (mag_norm ** 0.35)

    dur = len(x) / sr
    ax.imshow(
        vis.T,
        origin="lower",
        aspect="auto",
        extent=[0.0, dur, 0.0, float(freqs[f_mask][-1]) / 1000.0],
        cmap="inferno",
        vmin=0.0,
        vmax=np.pi * 0.85,
    )
    if title:
        ax.set_title(title, fontsize=8.5, fontweight="semibold", pad=3)
    if show_ylabel:
        ax.set_ylabel("Freq (kHz)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.set_yticklabels([])
    if show_xlabel:
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    else:
        ax.set_xticklabels([])


def make_fig_phase_modes(
    records: List[Dict[str, Any]],
    out_path: Path,
) -> Optional[Path]:
    """
    Visual & quantitative comparison of phase regularization and reconstruction modes
    on CNN14 Synthesizer synthesis from white noise:
      Row 1: Log-Mel Spectrogram (50 Hz - 8 kHz)
      Row 2: Second-Order Phase Flutter Map |Delta^2 phi(t, f)|
      Row 3: 40 ms Phase-Space Delay Attractor x[n] vs x[n + tau]
      Row 4: Phase Error, Spectral Flatness, Synthesizer Prob, and Envelope CV
    """
    order = ["phase_none", "phase_w0.5", "phase_w2.0", "phase_hybrid", "phase_gl"]
    stats = _group_stats(records, "phase", order)
    if not stats:
        return None

    n_cols = len(stats)
    fig = plt.figure(figsize=(3.1 * n_cols, 10.6), dpi=200)
    gs = GridSpec(4, n_cols, height_ratios=[1.2, 1.1, 1.05, 1.35], hspace=0.40, wspace=0.22, figure=fig)

    for c, st in enumerate(stats):
        x, sr = _load_mono(Path(st["rep_wav"]))

        ax_mel = fig.add_subplot(gs[0, c])
        _plot_logmel_panel(
            ax_mel, x, sr,
            title=st["label"],
            show_ylabel=(c == 0), show_xlabel=True, f_max=8000.0,
        )

        ax_pa = fig.add_subplot(gs[1, c])
        _plot_phase_accel_panel(
            ax_pa, x, sr,
            title="Phase Flutter |d2 phi|" if c == 0 else "",
            show_ylabel=(c == 0), show_xlabel=True, max_freq=8000.0,
        )

        ax_ph = fig.add_subplot(gs[2, c])
        _plot_phase_attractor(
            ax_ph, x, sr=sr, delay_samples=8, window_ms=40.0,
            title="40 ms Phase Attractor" if c == 0 else "",
            show_ylabel=(c == 0), show_xlabel=True,
        )

    bot_gs = gs[3, :].subgridspec(1, 2, wspace=0.28)
    x_pos = np.arange(n_cols)
    short_labels = [s["label"].replace("\n", " ") for s in stats]
    w = 0.36

    # Left bar chart: Phase Flutter Error & Spectral Flatness
    ax_b1 = fig.add_subplot(bot_gs[0, 0])
    ph_m = [s["phase_error_mean"] for s in stats]
    ph_s = [s["phase_error_std"] for s in stats]
    fl_m = [s["flatness_mean"] for s in stats]
    fl_s = [s["flatness_std"] for s in stats]
    ax_b1.bar(x_pos - w / 2, ph_m, w, yerr=ph_s, capsize=3, label="Phase Flutter Error", color="#1f77b4", alpha=0.88)
    ax_b1.bar(x_pos + w / 2, fl_m, w, yerr=fl_s, capsize=3, label="Spectral Flatness", color="#d62728", alpha=0.88)
    ax_b1.set_title("Phase Coherence & Tonality", fontsize=9.5, fontweight="semibold")
    ax_b1.set_xticks(x_pos)
    ax_b1.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=7.5)
    ax_b1.legend(fontsize=8)
    ax_b1.grid(True, axis="y", alpha=0.3)

    # Right bar chart: Target Class Activation & Envelope Variation
    ax_b2 = fig.add_subplot(bot_gs[0, 1])
    pr_m = [s.get("synth_prob_mean", 0.0) for s in stats]
    pr_s = [s.get("synth_prob_std", 0.0) for s in stats]
    ev_m = [s["env_cv_mean"] for s in stats]
    ev_s = [s["env_cv_std"] for s in stats]
    ax_b2.bar(x_pos - w / 2, pr_m, w, yerr=pr_s, capsize=3, label="Synthesizer Prob.", color="#2ca02c", alpha=0.88)
    ax_b2.bar(x_pos + w / 2, ev_m, w, yerr=ev_s, capsize=3, label="Envelope CV", color="#9467bd", alpha=0.88)
    ax_b2.set_title("Semantic Retention & Dynamic Range", fontsize=9.5, fontweight="semibold")
    ax_b2.set_xticks(x_pos)
    ax_b2.set_xticklabels(short_labels, rotation=20, ha="right", fontsize=7.5)
    ax_b2.legend(fontsize=8)
    ax_b2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Phase Regularization & Reconstruction Modes (CNN14 Synthesizer from White Noise)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig_phase_coherence_bar(
    records: List[Dict[str, Any]],
    out_path: Path,
) -> Optional[Path]:
    """Standalone Phase Coherence & Tonality bar chart across phase regularization modes."""
    order = ["phase_none", "phase_w0.5", "phase_w2.0", "phase_hybrid", "phase_gl"]
    stats = _group_stats(records, "phase", order)
    if not stats:
        return None

    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=200)
    x_pos = np.arange(len(stats))
    short_labels = [s["label"].replace("\n", " ") for s in stats]
    w = 0.36

    ph_m = [s["phase_error_mean"] for s in stats]
    ph_s = [s["phase_error_std"] for s in stats]
    fl_m = [s["flatness_mean"] for s in stats]
    fl_s = [s["flatness_std"] for s in stats]

    ax.bar(x_pos - w / 2, ph_m, w, yerr=ph_s, capsize=3, label="Phase Flutter Error", color="#1f77b4", alpha=0.88)
    ax.bar(x_pos + w / 2, fl_m, w, yerr=fl_s, capsize=3, label="Spectral Flatness", color="#d62728", alpha=0.88)
    ax.set_title("Phase Coherence & Tonality Across Phase Modes", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_labels, rotation=22, ha="right", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(True, axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def make_fig_class_transformation(
    records: List[Dict[str, Any]],
    musical_wav: Optional[Path],
    out_path: Path,
    device: torch.device,
) -> Optional[Path]:
    """
    Demonstrates classifier-guided transformation on a musical source (eq_piano.m4a):
      Row 1: Log-Mel Spectrogram
      Row 2: Spectral Residual (Dreamed - Original dB)
      Row 3: Top-6 PANNs CNN14 Predicted AudioSet Class Probabilities
    """
    if musical_wav is None or not musical_wav.exists():
        return None
    class_targets = ["Synthesizer", "Electric guitar", "Thunderstorm"]
    items: List[Tuple[str, Optional[str], Path]] = [("Original\n(Piano Excerpt)", None, musical_wav)]
    for cls_name in class_targets:
        safe_cls = cls_name.lower().replace(" ", "_")
        cond = f"class_morph_{safe_cls}"
        matches = [r for r in records if r["suite"] == "classes" and r["condition"] == cond]
        if matches:
            items.append((f"Target:\n{cls_name}", cls_name, Path(matches[0]["wav_path"])))
    if len(items) < 2:
        return None

    model = load_model("cnn14", sample_rate=32000, load_pretrained=True, device=device)
    model.eval()

    x_orig, sr_orig = _load_mono(musical_wav)
    mel_orig_db, hz_pts = _compute_log_mel_db(x_orig, sr_orig, n_mels=80, hop=256, f_max=10000.0)
    tick_freqs = [100, 300, 1000, 3000, 8000]
    tick_pos = [float(np.argmin(np.abs(hz_pts - tf))) for tf in tick_freqs if tf < 10000.0]
    tick_lbl = ["100", "300", "1k", "3k", "8k"][: len(tick_pos)]

    n_cols = len(items)
    fig = plt.figure(figsize=(3.8 * n_cols, 6.4), dpi=200)
    gs = GridSpec(2, n_cols, height_ratios=[1.2, 1.35], hspace=0.42, wspace=0.72, figure=fig)

    for c, (disp_title, tgt_cls, wav_p) in enumerate(items):
        x, sr = _load_mono(wav_p)

        ax_mel = fig.add_subplot(gs[0, c])
        _plot_logmel_panel(
            ax_mel, x, sr, title=disp_title, show_ylabel=(c == 0), show_xlabel=True, f_max=10000.0
        )

        # Row 2: Top-6 PANNs predictions on this waveform
        t = torch.from_numpy(x.astype(np.float32)).unsqueeze(0).to(device)
        if sr != 32000:
            t = aF.resample(t, orig_freq=sr, new_freq=32000)
        probs = model(t)["clipwise_output"][0]
        topv, topi = torch.topk(probs, 6)
        labels_top = [model.labels.get(int(i), str(int(i))) for i in topi]
        vals_top = [float(v) for v in topv]
        # Ensure target class is visible even if ranked below top-6
        if tgt_cls is not None:
            tgt_idx = model.get_class_index(tgt_cls)
            tgt_label = model.labels.get(tgt_idx, tgt_cls)
            if tgt_label not in labels_top:
                labels_top[-1] = tgt_label
                vals_top[-1] = float(probs[tgt_idx].item())

        ax_bar = fig.add_subplot(gs[1, c])
        y_pos = np.arange(len(labels_top))[::-1]
        bar_colors = []
        for lbl in labels_top:
            if tgt_cls is not None and lbl.lower() == tgt_cls.lower():
                bar_colors.append("#d62728")
            elif any(k in lbl.lower() for k in ("piano", "keyboard")):
                bar_colors.append("#1f77b4")
            else:
                bar_colors.append("#7f8c8d")
        ax_bar.barh(y_pos, vals_top, color=bar_colors, alpha=0.88, edgecolor="k", linewidth=0.5)
        ax_bar.set_yticks(y_pos)
        short_lbls = [lbl if len(lbl) <= 18 else lbl[:16] + ".." for lbl in labels_top]
        ax_bar.set_yticklabels(short_lbls, fontsize=7)
        ax_bar.set_xlim(0.0, 1.15)
        ax_bar.set_xlabel("PANNs Prob.", fontsize=7.5)
        ax_bar.tick_params(axis="x", labelsize=7)
        ax_bar.grid(True, axis="x", alpha=0.3)
        for yp, vp in zip(y_pos, vals_top):
            ax_bar.text(vp + 0.02, yp, f"{vp:.2f}", va="center", fontsize=6.5)
        if c == 0:
            ax_bar.set_title("Top-6 AudioSet Predictions", fontsize=8.5, fontweight="semibold", pad=3)

    fig.suptitle(
        "Classifier-Guided Transformation on Piano Excerpt (Red = Target Class, Blue = Piano/Keyboard)",
        fontsize=12, fontweight="bold", y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


DUCKING_BANDS: List[Tuple[str, str, float, float]] = [
    ("low", "Low (30-150 Hz)", 30.0, 150.0),
    ("mid", "Mid (150 Hz-2 kHz)", 150.0, 2000.0),
    ("high", "High (2-12 kHz)", 2000.0, 12000.0),
]


def _align_to_reference(wav_path: Path, target_sr: int, target_len: int) -> np.ndarray:
    """Loads a WAV as mono float64 and resamples/pads/trims to match reference sr and length."""
    x, sr = _load_mono(wav_path)
    if sr != target_sr:
        frac = Fraction(target_sr / sr).limit_denominator(512)
        xt = torch.from_numpy(x.astype(np.float32)).unsqueeze(0)
        if frac.numerator != frac.denominator:
            xt = aF.resample(xt, orig_freq=frac.denominator, new_freq=frac.numerator)
        x = xt.squeeze(0).numpy().astype(np.float64)
    if len(x) > target_len:
        x = x[:target_len]
    elif len(x) < target_len:
        x = np.pad(x, (0, target_len - len(x)))
    return x


def _bandpass_zero_phase(
    x: np.ndarray,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Applies a zero-phase Butterworth bandpass filter safely below Nyquist."""
    nyq = sr / 2.0
    lo = max(5.0, float(lo_hz))
    hi = min(float(hi_hz), nyq - 100.0)
    if hi <= lo + 1.0:
        return np.zeros_like(x)
    sos = signal.butter(order, [lo, hi], btype="band", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def _short_time_rms(x: np.ndarray, win: int = 512, hop: int = 128) -> np.ndarray:
    """Computes frame-aligned short-time RMS envelope using uniform sliding windows."""
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    return np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)


def _detect_kick_onsets(
    orig_x: np.ndarray,
    sr: int,
    win: int = 512,
    hop: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detects distinct 808 kick onset frames from the 30-150 Hz band envelope."""
    low_x = _bandpass_zero_phase(orig_x, sr, 30.0, 150.0)
    env = _short_time_rms(low_x, win=win, hop=hop)
    t_env = (np.arange(len(env)) * hop + win / 2.0) / float(sr)

    min_peak_dist = max(1, int(round(0.30 * sr / hop)))
    peak_height = max(0.04, 0.25 * float(np.max(env)))
    peaks, _ = signal.find_peaks(env, height=peak_height, distance=min_peak_dist)

    min_onset_sep = max(1, int(round(0.25 * sr / hop)))
    lookback = max(1, int(round(0.08 * sr / hop)))
    onsets: List[int] = []
    for pk in peaks:
        thr = 0.15 * env[pk]
        j = int(pk)
        min_j = max(0, int(pk) - lookback)
        while j > min_j and env[j] > thr:
            j -= 1
        if not onsets or (j - onsets[-1]) >= min_onset_sep:
            onsets.append(j)
    return np.array(onsets, dtype=int), env, t_env


def _waveform_headroom_stats(x: np.ndarray) -> Dict[str, float]:
    """Computes crest factor and clipping / clamp-limit proximity diagnostics."""
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    peak = float(np.max(np.abs(x)) + 1e-12)
    crest_db = float(20.0 * np.log10(peak / rms))
    near_clamp_pct = float(np.mean(np.abs(x) >= 0.94) * 100.0)
    near_peak_pct = float(np.mean(np.abs(x) >= 0.99 * peak) * 100.0)
    hi = np.abs(x) >= 0.90 * peak
    flat_top_runs = int(np.sum(hi[:-1] & hi[1:] & (np.abs(np.diff(x)) < 1e-4))) if len(x) > 1 else 0
    return {
        "rms": rms,
        "peak": peak,
        "crest_db": crest_db,
        "near_clamp_pct": near_clamp_pct,
        "near_peak_pct": near_peak_pct,
        "flat_top_runs": flat_top_runs,
    }


def _compute_phase_band_weights_and_grad(
    orig_x: np.ndarray,
    sr: int,
    speed_factor: float = 0.4,
) -> Dict[str, Any]:
    """
    Measures how phase_continuity_loss concentrates |p_t||p_{t+1}| weight and gradient
    energy onto kick windows at the optimization sample rate (32 kHz * speed_factor).
    """
    target_sr = 32000
    ratio = target_sr / (sr * speed_factor)
    frac = Fraction(ratio).limit_denominator(512)
    xt = torch.from_numpy(orig_x.astype(np.float32)).unsqueeze(0)
    w32 = aF.resample(xt, orig_freq=frac.denominator, new_freq=frac.numerator) if frac.numerator != frac.denominator else xt
    w32 = w32.clone().detach().requires_grad_(True)

    win = torch.hann_window(1024, periodic=True)
    stft = torch.stft(
        w32,
        n_fft=1024,
        hop_length=320,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    ).unsqueeze(1).transpose(2, 3)
    r, i = stft.real, stft.imag
    loss_ph = phase_continuity_loss(r, i)
    grad = torch.autograd.grad(loss_ph, w32)[0].squeeze(0).detach().numpy()

    with torch.no_grad():
        r0, i0 = r[:, :, :-1, :], i[:, :, :-1, :]
        r1, i1 = r[:, :, 1:, :], i[:, :, 1:, :]
        pr = r1 * r0 + i1 * i0
        pi_ = i1 * r0 - r1 * i0
        pr0, pi0 = pr[:, :, :-1, :], pi_[:, :, :-1, :]
        pr1, pi1 = pr[:, :, 1:, :], pi_[:, :, 1:, :]
        mag0 = torch.sqrt(pr0.pow(2) + pi0.pow(2) + 1e-12)
        mag1 = torch.sqrt(pr1.pow(2) + pi1.pow(2) + 1e-12)
        mag_prod = (mag0 * mag1).squeeze(0).squeeze(0).numpy()  # (T-2, F)

    freqs_opt = np.fft.rfftfreq(1024, d=1.0 / target_sr)
    freqs_playback = freqs_opt / speed_factor
    total_w = float(mag_prod.sum() + 1e-12)
    phase_weight_fracs: Dict[str, float] = {}
    for bkey, _, lo, hi in DUCKING_BANDS:
        # Include <30 Hz bins inside low band because speed_factor=0.4 shifts 54 Hz down to ~21.6 Hz
        lo_eff = 0.0 if bkey == "low" else lo
        m = (freqs_playback >= lo_eff) & (freqs_playback < hi)
        phase_weight_fracs[bkey] = float(mag_prod[:, m].sum() / total_w)

    # Kick vs inter-kick gradient RMS at optimization sample rate
    w_np = w32.detach().squeeze(0).numpy()
    low_opt = _bandpass_zero_phase(w_np, target_sr, max(8.0, 30.0 * speed_factor), 150.0 * speed_factor)
    k_win = 1600
    k_env = np.sqrt(np.convolve(low_opt ** 2, np.ones(k_win) / k_win, mode="same") + 1e-12)
    is_kick = k_env > np.percentile(k_env, 75)
    is_quiet = k_env < np.percentile(k_env, 25)
    g_kick = float(np.sqrt(np.mean(grad[is_kick] ** 2) + 1e-18))
    g_quiet = float(np.sqrt(np.mean(grad[is_quiet] ** 2) + 1e-18))

    # Original audio PSD band energy fractions
    f_psd, pxx = signal.welch(orig_x, fs=sr, nperseg=min(16384, len(orig_x)))
    tot_pwr = float(np.trapz(pxx, f_psd) + 1e-15)
    psd_fracs: Dict[str, float] = {}
    for bkey, _, lo, hi in DUCKING_BANDS:
        m = (f_psd >= lo) & (f_psd < min(hi, sr / 2.0 - 50.0))
        psd_fracs[bkey] = float(np.trapz(pxx[m], f_psd[m]) / tot_pwr) if np.any(m) else 0.0

    return {
        "speed_factor": speed_factor,
        "initial_phase_loss": float(loss_ph.item()),
        "phase_weight_frac": phase_weight_fracs,
        "psd_power_frac": psd_fracs,
        "grad_phase_rms_kick": g_kick,
        "grad_phase_rms_quiet": g_quiet,
        "grad_phase_kick_quiet_ratio": float(g_kick / (g_quiet + 1e-18)),
        "psd_freqs": f_psd,
        "psd_vals": pxx,
    }


def _analyze_signal_bands(
    x: np.ndarray,
    sr: int,
    onsets: np.ndarray,
    orig_low_env: np.ndarray,
    win: int = 512,
    hop: int = 128,
    pre_ms: float = 100.0,
    post_ms: float = 350.0,
) -> Dict[str, Any]:
    """Computes headroom, 3-band short-time RMS envelopes, and peri-kick averages for one waveform."""
    pre_f = max(1, int(round(pre_ms * 1e-3 * sr / hop)))
    post_f = max(1, int(round(post_ms * 1e-3 * sr / hop)))
    kick_end_f = pre_f + max(1, int(round(150.0 * 1e-3 * sr / hop)))

    headroom = _waveform_headroom_stats(x)
    band_data: Dict[str, Any] = {}
    band_powers: Dict[str, float] = {}

    for bkey, _, lo, hi in DUCKING_BANDS:
        bx = _bandpass_zero_phase(x, sr, lo, hi)
        env = _short_time_rms(bx, win=win, hop=hop)
        min_len = min(len(env), len(orig_low_env))
        corr = float(np.corrcoef(orig_low_env[:min_len], env[:min_len])[0, 1]) if np.std(env[:min_len]) > 1e-12 else 0.0

        epochs = np.array([
            env[on - pre_f : on + post_f]
            for on in onsets
            if (on - pre_f) >= 0 and (on + post_f) <= len(env)
        ])
        if len(epochs) == 0:
            avg_env = np.full(pre_f + post_f, float(np.mean(env)), dtype=np.float64)
        else:
            avg_env = epochs.mean(axis=0)

        pre_rms = float(np.mean(avg_env[:pre_f]) + 1e-12)
        kick_rms = float(np.mean(avg_env[pre_f:kick_end_f]) + 1e-12)
        tail_rms = float(np.mean(avg_env[kick_end_f:]) + 1e-12)
        avg_rel_db = 20.0 * np.log10(np.maximum(avg_env, 1e-12) / pre_rms)
        kick_vs_pre_db = float(20.0 * np.log10(kick_rms / pre_rms))
        b_rms = float(np.sqrt(np.mean(bx ** 2) + 1e-12))
        band_powers[bkey] = b_rms ** 2

        band_data[bkey] = {
            "band_rms": b_rms,
            "pre_rms": pre_rms,
            "kick_rms": kick_rms,
            "tail_rms": tail_rms,
            "kick_vs_pre_db": kick_vs_pre_db,
            "corr_with_orig_kick": corr,
            "env": env,
            "peri_rms": avg_env,
            "peri_rel_db": avg_rel_db,
        }

    tot_band_pwr = sum(band_powers.values()) + 1e-15
    for bkey in band_data:
        band_data[bkey]["band_energy_share"] = float(band_powers[bkey] / tot_band_pwr)

    return {
        "headroom": headroom,
        "bands": band_data,
    }


def compute_ducking_report(
    records: List[Dict[str, Any]],
    drum_wav: Optional[Path],
    out_dir: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """
    Analyzes the phase-regularized ducking/sidechain suite across Original, Final Mix,
    and Isolated Neural Residual in Low (30-150 Hz), Mid (150 Hz-2 kHz), and High (2-12 kHz) bands.
    """
    duck_rows = [r for r in records if r["suite"] == "ducking"]
    if not duck_rows or drum_wav is None or not drum_wav.exists():
        return None

    orig_x, sr = _load_mono(drum_wav)
    win, hop = 512, 128
    onsets, orig_low_env, t_env = _detect_kick_onsets(orig_x, sr, win=win, hop=hop)
    pre_f = max(1, int(round(100.0 * 1e-3 * sr / hop)))
    post_f = max(1, int(round(350.0 * 1e-3 * sr / hop)))
    rel_ms = (np.arange(-pre_f, post_f) * hop) / float(sr) * 1000.0

    mech = _compute_phase_band_weights_and_grad(orig_x, sr, speed_factor=0.4)
    orig_stats = _analyze_signal_bands(orig_x, sr, onsets, orig_low_env, win=win, hop=hop)

    cond_order = ["duck_cnn14_pw0", "duck_cnn14_pw5", "duck_wavegram_pw0", "duck_wavegram_pw5"]
    runs: Dict[str, Any] = {}
    for cond in cond_order:
        matches = [r for r in duck_rows if r["condition"] == cond]
        if not matches:
            continue
        wav_p = Path(matches[0]["wav_path"])
        res_p = wav_p.parent / "dream_residual.wav"
        mix_x = _align_to_reference(wav_p, sr, len(orig_x))
        mix_stats = _analyze_signal_bands(mix_x, sr, onsets, orig_low_env, win=win, hop=hop)
        res_stats = None
        if res_p.exists():
            res_x = _align_to_reference(res_p, sr, len(orig_x))
            res_stats = _analyze_signal_bands(res_x, sr, onsets, orig_low_env, win=win, hop=hop)
        runs[cond] = {
            "label": matches[0]["label"],
            "model_type": matches[0]["model_type"],
            "wav_path": str(wav_p),
            "residual_path": str(res_p) if res_p.exists() else None,
            "mix": mix_stats,
            "residual": res_stats,
        }

    if not runs:
        return None

    report = {
        "drum_wav": str(drum_wav),
        "sample_rate": int(sr),
        "duration_s": float(len(orig_x) / sr),
        "num_kicks_detected": int(len(onsets)),
        "t_env": t_env,
        "rel_ms": rel_ms,
        "orig_low_env": orig_low_env,
        "mechanism": mech,
        "original": orig_stats,
        "runs": runs,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

        def _strip_arrays(stats_obj: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
            if stats_obj is None:
                return None
            return {
                "headroom": stats_obj["headroom"],
                "bands": {
                    bk: {
                        k: v for k, v in bdict.items()
                        if k not in ("env", "peri_rms", "peri_rel_db")
                    }
                    for bk, bdict in stats_obj["bands"].items()
                },
            }

        serializable = {
            "drum_wav": report["drum_wav"],
            "sample_rate": report["sample_rate"],
            "duration_s": report["duration_s"],
            "num_kicks_detected": report["num_kicks_detected"],
            "mechanism": {
                k: v for k, v in mech.items()
                if k not in ("psd_freqs", "psd_vals")
            },
            "original": _strip_arrays(orig_stats),
            "runs": {
                cond: {
                    "label": rdata["label"],
                    "model_type": rdata["model_type"],
                    "wav_path": rdata["wav_path"],
                    "residual_path": rdata["residual_path"],
                    "mix": _strip_arrays(rdata["mix"]),
                    "residual": _strip_arrays(rdata["residual"]),
                }
                for cond, rdata in runs.items()
            },
        }
        with open(out_dir / "ducking_analysis.json", "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)
        print(f"Saved ducking analysis report to: {out_dir / 'ducking_analysis.json'}")

    return report


def _plot_ducking_residual_traces(
    fig: plt.Figure,
    parent_spec: Any,
    report: Dict[str, Any],
) -> None:
    """Plots stacked CNN14 and Wavegram isolated-residual 2-12 kHz RMS traces over a 4s excerpt."""
    runs = report["runs"]
    t_env = report["t_env"]
    orig_low_env = report["orig_low_env"]

    ts_gs = parent_spec.subgridspec(2, 1, hspace=0.28)
    t_lo, t_hi = 0.3, min(4.3, float(t_env[-1]))
    t_mask = (t_env >= t_lo) & (t_env <= t_hi)

    pair_specs = [
        ("CNN14 (conv_block1) Isolated Residual 2-12 kHz", "duck_cnn14_pw0", "duck_cnn14_pw5", True),
        ("Wavegram (pre_block1) Isolated Residual 2-12 kHz", "duck_wavegram_pw0", "duck_wavegram_pw5", False),
    ]
    for sub_i, (sub_title, c0, c5, hide_x) in enumerate(pair_specs):
        ax_t = fig.add_subplot(ts_gs[sub_i, 0])
        ax_k = ax_t.twinx()
        ax_k.fill_between(
            t_env[t_mask], 0.0, orig_low_env[t_mask],
            color="#888888", alpha=0.24, label="Kick (30–150 Hz)",
        )
        ax_k.set_ylim(0.0, float(np.max(orig_low_env[t_mask]) * 1.15 + 1e-6))
        ax_k.set_ylabel("Kick RMS", fontsize=7.5, color="#666666")
        ax_k.tick_params(axis="y", labelsize=6.5, colors="#666666")

        ymax_r = 0.01
        if c0 in runs and runs[c0]["residual"] is not None:
            e0 = runs[c0]["residual"]["bands"]["high"]["env"][t_mask]
            ax_t.plot(t_env[t_mask], e0, color="#1f77b4", ls="--", lw=1.25, label="Phase weight = 0")
            ymax_r = max(ymax_r, float(np.max(e0)))
        if c5 in runs and runs[c5]["residual"] is not None:
            e5 = runs[c5]["residual"]["bands"]["high"]["env"][t_mask]
            ax_t.plot(t_env[t_mask], e5, color="#d62728", ls="-", lw=1.35, label="Phase weight = 5")
            ymax_r = max(ymax_r, float(np.max(e5)))

        ax_t.set_xlim(t_lo, t_hi)
        ax_t.set_ylim(0.0, ymax_r * (1.36 if hide_x else 1.22))
        ax_t.set_zorder(ax_k.get_zorder() + 1)
        ax_t.patch.set_visible(False)
        ax_t.set_ylabel("Res. RMS", fontsize=7.5)
        ax_t.tick_params(axis="y", labelsize=7)
        ax_t.set_title(sub_title, fontsize=9.0, fontweight="semibold", pad=3)
        ax_t.grid(True, alpha=0.25)
        if hide_x:
            ax_t.set_xticklabels([])
            h1, l1 = ax_t.get_legend_handles_labels()
            h2, l2 = ax_k.get_legend_handles_labels()
            ax_t.legend(h1 + h2, l1 + l2, loc="upper right", ncol=3, fontsize=6.8, frameon=True)
        else:
            ax_t.set_xlabel("Time (s)", fontsize=8.5)
            ax_t.tick_params(axis="x", labelsize=7.5)


def make_fig_phase_ducking_traces(
    records: List[Dict[str, Any]],
    drum_wav: Optional[Path],
    out_path: Path,
    report: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """Isolated figure comparing CNN14 and Wavegram high-band (2-12 kHz) residual envelopes over time."""
    if report is None:
        report = compute_ducking_report(records, drum_wav, out_dir=None)
    if report is None:
        return None

    fig = plt.figure(figsize=(10.2, 4.8), dpi=200)
    gs = GridSpec(1, 1, figure=fig)
    _plot_ducking_residual_traces(fig, gs[0, 0], report)
    fig.suptitle(
        "Optimization-Mediated Spectral Ducking",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig_phase_ducking(
    records: List[Dict[str, Any]],
    drum_wav: Optional[Path],
    out_path: Path,
    report: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """
    Publication figure establishing how magnitude-weighted second-order phase regularization
    produces rhythmic spectral ducking in the isolated neural residual and final mix.
    """
    if report is None:
        report = compute_ducking_report(records, drum_wav, out_dir=None)
    if report is None:
        return None

    runs = report["runs"]
    orig_stats = report["original"]
    mech = report["mechanism"]
    t_env = report["t_env"]
    rel_ms = report["rel_ms"]
    orig_low_env = report["orig_low_env"]

    fig = plt.figure(figsize=(15.4, 14.0), dpi=200)
    gs = GridSpec(4, 3, height_ratios=[1.25, 1.05, 1.05, 1.12], hspace=0.48, wspace=0.28, figure=fig)

    # -----------------------------------------------------------------------
    # Row 1 Left: 808 Spectrum + Phase-Loss |p_t||p_{t+1}| Weight Concentration
    # -----------------------------------------------------------------------
    ax_psd = fig.add_subplot(gs[0, 0])
    f_psd = mech["psd_freqs"]
    pxx_db = 10.0 * np.log10(mech["psd_vals"] + 1e-15)
    f_mask = (f_psd >= 20.0) & (f_psd <= 12000.0)
    ax_psd.semilogx(f_psd[f_mask], pxx_db[f_mask], color="#222222", lw=1.3)
    band_shades = [
        ("low", 30.0, 150.0, "#d62728", "Low\n30-150"),
        ("mid", 150.0, 2000.0, "#ff7f0e", "Mid\n150-2k"),
        ("high", 2000.0, 12000.0, "#1f77b4", "High\n2k-12k"),
    ]
    ymin, ymax = float(np.percentile(pxx_db[f_mask], 5.0)) - 3.0, float(np.max(pxx_db[f_mask])) + 8.0
    for bkey, lo, hi, col, blbl in band_shades:
        ax_psd.axvspan(lo, hi, color=col, alpha=0.11)
        bm = (f_psd >= lo) & (f_psd < hi)
        ax_psd.fill_between(f_psd[bm], ymin, pxx_db[bm], color=col, alpha=0.22)
        pwr_pct = mech["psd_power_frac"][bkey] * 100.0
        pwt_pct = mech["phase_weight_frac"][bkey] * 100.0
        x_mid = np.sqrt(lo * hi)
        ax_psd.text(
            x_mid,
            ymax - 2.0,
            f"{blbl}\n{pwr_pct:.1f}% pwr\n{pwt_pct:.1f}% $\\phi$-wt",
            ha="center",
            va="top",
            fontsize=7.0,
            fontweight="semibold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.82, lw=0.6),
        )
    ax_psd.set_xlim(25.0, 12000.0)
    ax_psd.set_ylim(ymin, ymax)
    ax_psd.set_xticks([30, 60, 150, 500, 2000, 6000, 12000])
    ax_psd.set_xticklabels(["30", "60", "150", "500", "2k", "6k", "12k"], fontsize=7.5)
    ax_psd.set_xlabel("Frequency (Hz)", fontsize=8.5)
    ax_psd.set_ylabel("PSD (dB)", fontsize=8.5)
    ax_psd.set_title(
        f"808 Spectrum & $|p_t||p_{{t+1}}|$ Weight\n"
        f"(grad$_{{\\phi}}$ kick/quiet: {mech['grad_phase_kick_quiet_ratio']:.1f}x)",
        fontsize=9.5,
        fontweight="semibold",
        pad=5,
    )
    ax_psd.grid(True, which="both", alpha=0.25)

    # -----------------------------------------------------------------------
    # Row 1 Right (cols 1-2): 4.0s Time-Domain Pumping Trace (Isolated Residual)
    # -----------------------------------------------------------------------
    _plot_ducking_residual_traces(fig, gs[0, 1:], report)

    # Shared line styles across Rows 2 & 3
    curve_styles = [
        ("duck_cnn14_pw0", "CNN14 pw=0", "#1f77b4", "--", 1.5),
        ("duck_cnn14_pw5", "CNN14 pw=5", "#d62728", "-", 1.8),
        ("duck_wavegram_pw0", "Wavegram pw=0", "#17becf", "--", 1.5),
        ("duck_wavegram_pw5", "Wavegram pw=5", "#ff7f0e", "-", 1.8),
    ]

    # -----------------------------------------------------------------------
    # Row 2: Final Mix (dreamed_audio.wav) Peri-Kick Envelopes across 3 Bands
    # -----------------------------------------------------------------------
    for col_i, (bkey, btitle, _, _) in enumerate(DUCKING_BANDS):
        ax = fig.add_subplot(gs[1, col_i])
        ax.axvline(0.0, color="#333333", ls=":", lw=1.0, alpha=0.7)
        ax.plot(rel_ms, orig_stats["bands"][bkey]["peri_rms"], color="#111111", ls=":", lw=1.4, label="Original 808")
        for cond, lbl, col, ls, lw in curve_styles:
            if cond in runs:
                y = runs[cond]["mix"]["bands"][bkey]["peri_rms"]
                ax.plot(rel_ms, y, color=col, ls=ls, lw=lw, label=lbl)
        ax.set_xlim(rel_ms[0], rel_ms[-1])
        ax.set_title(f"Final Mix: {btitle}", fontsize=9.5, fontweight="semibold", pad=4)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, alpha=0.28)
        if col_i == 0:
            ax.set_ylabel("Peri-Kick RMS", fontsize=8.5)
            ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    # -----------------------------------------------------------------------
    # Row 3: Isolated Neural Residual (dream_residual.wav) Peri-Kick Gain (dB)
    # -----------------------------------------------------------------------
    for col_i, (bkey, btitle, _, _) in enumerate(DUCKING_BANDS):
        ax = fig.add_subplot(gs[2, col_i])
        ax.axhline(0.0, color="#666666", ls=":", lw=0.9, alpha=0.8)
        ax.axvline(0.0, color="#333333", ls=":", lw=1.0, alpha=0.7)
        for cond, lbl, col, ls, lw in curve_styles:
            if cond in runs and runs[cond]["residual"] is not None:
                y_db = runs[cond]["residual"]["bands"][bkey]["peri_rel_db"]
                ax.plot(rel_ms, y_db, color=col, ls=ls, lw=lw, label=lbl)
        ax.set_xlim(rel_ms[0], rel_ms[-1])
        ax.set_xlabel("Time Relative to Kick Onset (ms)", fontsize=8.0)
        ax.set_title(f"Isolated Residual: {btitle}", fontsize=9.5, fontweight="semibold", pad=4)
        ax.tick_params(labelsize=7.5)
        ax.grid(True, alpha=0.28)
        if col_i == 0:
            ax.set_ylabel(r"$\Delta$RMS vs Pre-Kick (dB)", fontsize=8.5)
            ax.legend(loc="upper right", fontsize=6.8, frameon=True)

    # -----------------------------------------------------------------------
    # Row 4: Quantitative Hypothesis Diagnostics (A: Masking vs B: Ducking vs C: Clipping)
    # -----------------------------------------------------------------------
    bar_conds = [c for c in ("duck_cnn14_pw0", "duck_cnn14_pw5", "duck_wavegram_pw0", "duck_wavegram_pw5") if c in runs]
    short_names = [runs[c]["label"].replace("Wavegram ", "WG\n").replace("CNN14 ", "CNN14\n") for c in bar_conds]
    x_pos = np.arange(len(bar_conds))
    w = 0.36

    # Panel 4A: High-Band (2-12 kHz) Kick Modulation Depth (dB)
    ax_mod = fig.add_subplot(gs[3, 0])
    mix_mod = [runs[c]["mix"]["bands"]["high"]["kick_vs_pre_db"] for c in bar_conds]
    res_mod = [
        runs[c]["residual"]["bands"]["high"]["kick_vs_pre_db"] if runs[c]["residual"] is not None else 0.0
        for c in bar_conds
    ]
    b1 = ax_mod.bar(x_pos - w / 2, mix_mod, w, label="Final Mix", color="#1f77b4", alpha=0.88, edgecolor="k", lw=0.5)
    b2 = ax_mod.bar(x_pos + w / 2, res_mod, w, label="Isolated Residual", color="#d62728", alpha=0.88, edgecolor="k", lw=0.5)
    ax_mod.axhline(0.0, color="#333333", lw=0.8)
    ax_mod.set_xticks(x_pos)
    ax_mod.set_xticklabels(short_names, fontsize=7.5)
    ax_mod.set_ylabel("Kick vs Pre-Kick (dB)", fontsize=8.0)
    ax_mod.set_title("High-Band (2-12 kHz) Kick Modulation", fontsize=9.5, fontweight="semibold")
    ax_mod.legend(fontsize=7.5, loc="lower left")
    ax_mod.grid(True, axis="y", alpha=0.3)
    ymin_m = min(min(mix_mod), min(res_mod), -2.0)
    ymax_m = max(max(mix_mod), max(res_mod), 2.0)
    ax_mod.set_ylim(ymin_m * 1.18 - 1.5, ymax_m + 3.8)
    for bar in list(b1) + list(b2):
        val = bar.get_height()
        va = "bottom" if val >= 0 else "top"
        dy = 0.45 if val >= 0 else -0.55
        ax_mod.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.1f}", ha="center", va=va, fontsize=6.6)

    # Panel 4B: High-Band vs Kick Envelope Correlation (r)
    ax_corr = fig.add_subplot(gs[3, 1])
    mix_corr = [runs[c]["mix"]["bands"]["high"]["corr_with_orig_kick"] for c in bar_conds]
    res_corr = [
        runs[c]["residual"]["bands"]["high"]["corr_with_orig_kick"] if runs[c]["residual"] is not None else 0.0
        for c in bar_conds
    ]
    c1 = ax_corr.bar(x_pos - w / 2, mix_corr, w, label="Final Mix", color="#1f77b4", alpha=0.88, edgecolor="k", lw=0.5)
    c2 = ax_corr.bar(x_pos + w / 2, res_corr, w, label="Isolated Residual", color="#d62728", alpha=0.88, edgecolor="k", lw=0.5)
    ax_corr.axhline(0.0, color="#333333", lw=0.8)
    ax_corr.set_xticks(x_pos)
    ax_corr.set_xticklabels(short_names, fontsize=7.5)
    ax_corr.set_ylabel("Pearson r w/ Kick Env.", fontsize=8.0)
    ax_corr.set_ylim(-1.02, 0.48)
    ax_corr.set_title("High-Band vs. Kick Correlation (r < 0 = Ducking)", fontsize=9.5, fontweight="semibold")
    ax_corr.legend(fontsize=7.5, loc="upper right")
    ax_corr.grid(True, axis="y", alpha=0.3)
    for bar in list(c1) + list(c2):
        val = bar.get_height()
        va = "bottom" if val >= 0 else "top"
        dy = 0.02 if val >= 0 else -0.03
        ax_corr.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=6.6)

    # Panel 4C: Crest Factor & Near-Clamp Saturation (Testing Clipping Hypothesis C)
    ax_cr = fig.add_subplot(gs[3, 2])
    crest_labels = ["Orig\n808"] + short_names
    x_cr = np.arange(len(crest_labels))
    w_cr = 0.37
    mix_crest = [orig_stats["headroom"]["crest_db"]] + [runs[c]["mix"]["headroom"]["crest_db"] for c in bar_conds]
    mix_clip = [orig_stats["headroom"]["near_clamp_pct"]] + [runs[c]["mix"]["headroom"]["near_clamp_pct"] for c in bar_conds]
    res_crest = [0.0] + [
        runs[c]["residual"]["headroom"]["crest_db"] if runs[c]["residual"] is not None else 0.0
        for c in bar_conds
    ]
    res_clip = [0.0] + [
        runs[c]["residual"]["headroom"]["near_clamp_pct"] if runs[c]["residual"] is not None else 0.0
        for c in bar_conds
    ]
    ax_cr.bar(x_cr[0], mix_crest[0], w_cr * 1.05, color="#555555", alpha=0.85, edgecolor="k", lw=0.5, label="Original")
    ax_cr.bar(x_cr[1:] - w_cr / 2, mix_crest[1:], w_cr, color="#1f77b4", alpha=0.88, edgecolor="k", lw=0.5, label="Final Mix")
    ax_cr.bar(x_cr[1:] + w_cr / 2, res_crest[1:], w_cr, color="#d62728", alpha=0.88, edgecolor="k", lw=0.5, label="Isolated Res.")
    ax_cr.set_xticks(x_cr)
    ax_cr.set_xticklabels(crest_labels, fontsize=7.5)
    ax_cr.set_ylabel("Crest Factor (dB)", fontsize=8.0)
    ax_cr.set_ylim(0.0, max(mix_crest + res_crest) * 1.42)
    ax_cr.set_title("Crest Factor (dB) & Near-Limit % (|x| >= 0.94)", fontsize=9.5, fontweight="semibold")
    ax_cr.legend(fontsize=7.0, loc="upper center", ncol=3, frameon=True, columnspacing=0.9)
    ax_cr.grid(True, axis="y", alpha=0.3)
    ax_cr.text(x_cr[0], mix_crest[0] + 0.3, f"{mix_crest[0]:.1f}\n{mix_clip[0]:.3f}%", ha="center", va="bottom", fontsize=5.8)
    for idx_b in range(1, len(x_cr)):
        ax_cr.text(
            x_cr[idx_b] - w_cr / 2 - 0.03, mix_crest[idx_b] + 0.3,
            f"{mix_crest[idx_b]:.1f}\n{mix_clip[idx_b]:.3f}%",
            ha="center", va="bottom", fontsize=5.5,
        )
        ax_cr.text(
            x_cr[idx_b] + w_cr / 2 + 0.03, res_crest[idx_b] + 0.3,
            f"{res_crest[idx_b]:.1f}\n{res_clip[idx_b]:.3f}%",
            ha="center", va="bottom", fontsize=5.5,
        )

    fig.suptitle(
        "Phase Regularization Creates Optimization-Time Spectral Ducking on 808 Loop (pw=0 vs. pw=5)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Export Tables & Main CLI
# ---------------------------------------------------------------------------

def save_metrics_tables(records: List[Dict[str, Any]], out_dir: Path) -> None:
    if not records:
        print("No evaluation records found; skipping CSV/JSON export.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    csv_path = out_dir / "metrics.csv"
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Aggregated summary per (suite, condition)
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["suite"], r["condition"]), []).append(r)

    summary_rows = []
    metric_keys = [
        k for k, v in records[0].items()
        if isinstance(v, (int, float)) and k not in ("seed",)
    ]
    for (suite, cond), rows in grouped.items():
        summary_rows.append({
            "suite": suite,
            "condition": cond,
            "label": rows[0]["label"].replace("\n", " "),
            "model_type": rows[0]["model_type"],
            "n_seeds": len(rows),
            **_aggregate_metric_stats(rows, metric_keys, round_digits=6),
        })

    summary_csv = out_dir / "summary_by_condition.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Saved per-run metrics to: {csv_path}")
    print(f"Saved condition summary to: {summary_csv}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled evaluation experiments & generate figures for the AudioDelirium paper."
    )
    parser.add_argument(
        "--out-dir", "-o", type=Path, default=Path("results/paper_eval"),
        help="Root output directory for runs, metrics CSV/JSON, and figures.",
    )
    parser.add_argument(
        "--suites", nargs="+",
        default=["layers", "channels", "schedules", "ablations", "phase", "classes", "ducking"],
        choices=["layers", "channels", "schedules", "ablations", "phase", "classes", "ducking"],
        help="Which evaluation suites to run.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 43, 44],
        help="Random seeds for repeated white-noise runs.",
    )
    parser.add_argument("--duration", type=float, default=1.5, help="Noise probe duration in seconds (default: 1.5).")
    parser.add_argument("--steps", type=int, default=30, help="Optimization steps for single-target runs (default: 30).")
    parser.add_argument(
        "--schedule-steps", type=int, default=48,
        help="Optimization steps for multi-stage schedules (default: 48, divisible by 6 stages).",
    )
    parser.add_argument(
        "--ducking-steps", type=int, default=50,
        help="Optimization steps for the 808 phase-ducking suite (default: 50).",
    )
    parser.add_argument(
        "--probe-cutoff", type=float, default=14000.0,
        help="High-frequency cutoff (Hz) during neutral layer/channel/schedule probes (default: 14000).",
    )
    parser.add_argument(
        "--channel-layer", type=str, default="conv_block3",
        help="Layer used for single-layer channel specialization suite (default: conv_block3).",
    )
    parser.add_argument(
        "--channels", type=int, nargs="+", default=DEFAULT_CHANNELS,
        help="Channel indices to evaluate in the channel specialization suite.",
    )
    parser.add_argument(
        "--musical-input", type=Path, default=Path("input_audio/eq_piano.m4a"),
        help="Optional musical source audio for schedule comparison alongside white noise.",
    )
    parser.add_argument(
        "--drum-input", type=Path, default=Path("input_audio/808_test.wav"),
        help="Optional rhythmic 808 drum loop audio for the phase-ducking suite.",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda', 'cpu', or auto).")
    parser.add_argument("--overwrite", action="store_true", help="Re-run even if dreamed_audio.wav already exists.")
    parser.add_argument("--figures-only", action="store_true", help="Skip optimization and build metrics/figures from existing runs.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke preset (1 seed, 1.0s audio, 12 steps, 6 channels).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.quick:
        args.seeds = [42]
        args.duration = 1.0
        args.steps = 12
        args.schedule_steps = 12
        args.ducking_steps = 12
        args.channels = [0, 16, 32, 64, 96, 128]

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ref_noise = ensure_reference_noise_wav(args.out_dir / "inputs" / "white_noise_ref.wav", duration_s=args.duration)
    musical_wav = None
    if args.musical_input and args.musical_input.exists():
        musical_wav = ensure_musical_excerpt_wav(
            args.musical_input,
            args.out_dir / "inputs" / "musical_excerpt.wav",
            max_duration_s=args.duration,
        )
    drum_wav = None
    cached_drum = args.out_dir / "inputs" / "drum_loop_ref.wav"
    if args.drum_input and args.drum_input.exists():
        drum_wav = ensure_drum_loop_wav(args.drum_input, cached_drum)
    elif cached_drum.exists():
        drum_wav = cached_drum

    jobs = build_experiment_jobs(
        suites=args.suites,
        ref_noise_wav=ref_noise,
        musical_wav=musical_wav,
        seeds=args.seeds,
        steps=args.steps,
        schedule_steps=args.schedule_steps,
        probe_cutoff=args.probe_cutoff,
        channel_layer=args.channel_layer,
        channels=args.channels,
        drum_wav=drum_wav,
        ducking_steps=args.ducking_steps,
    )
    print(f"Planned {len(jobs)} evaluation runs across suites: {args.suites}")

    records = run_jobs(
        jobs=jobs,
        out_dir=args.out_dir,
        device=device,
        skip_existing=not args.overwrite,
        figures_only=args.figures_only,
    )

    save_metrics_tables(records, args.out_dir)
    ducking_report = compute_ducking_report(records, drum_wav, out_dir=args.out_dir)

    fig_dir = args.out_dir / "figures"
    generated = [
        make_fig1_layer_atlas(records, "wavegram", WAVEGRAM_LAYERS, fig_dir / "fig1_layer_atlas_wavegram.png"),
        make_fig1_layer_atlas(records, "cnn14", CNN14_LAYERS, fig_dir / "fig1b_layer_atlas_cnn14.png"),
        make_fig2_channel_specialization(records, fig_dir / "fig2_channel_specialization.png"),
        make_fig3_layer_scheduling(records, fig_dir / "fig3_layer_scheduling.png"),
        make_fig3_layer_scheduling(
            records,
            fig_dir / "fig3b_layer_scheduling_musical.png",
            suite="schedules_musical",
            cond_prefix="musical_",
            title_suffix=" (Musical Source)",
        ),
        make_fig4_ablations(records, fig_dir / "fig4_control_ablations.png"),
        make_fig4_ablations(records, fig_dir / "fig4_control_ablations_small.png", include_freq_scale=False),
        make_fig_portrait_layers(records, fig_dir / "fig_portrait_layers.png"),
        make_fig_portrait_layers(records, fig_dir / "fig_portrait_layers_small.png", log_mel_only=True),
        make_fig_portrait_channels(records, fig_dir / "fig_portrait_channels.png"),
        make_fig_portrait_musical(records, musical_wav, fig_dir / "fig_portrait_musical_schedules.png"),
        make_fig_phase_modes(records, fig_dir / "fig_phase_modes.png"),
        make_fig_phase_coherence_bar(records, fig_dir / "fig_phase_coherence_bar.png"),
        make_fig_class_transformation(records, musical_wav, fig_dir / "fig_class_transformation.png", device),
        make_fig_phase_ducking(records, drum_wav, fig_dir / "fig_phase_ducking.png", report=ducking_report),
        make_fig_phase_ducking_traces(records, drum_wav, fig_dir / "fig_phase_ducking_traces.png", report=ducking_report),
    ]
    print("\nGenerated figures:")
    for p in generated:
        if p is not None:
            print(f"  - {p}")


if __name__ == "__main__":
    main()
