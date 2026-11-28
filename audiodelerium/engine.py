"""
Audio DeepDream Engine:
Audio-Native Neural Synthesis & Activation Maximization via PANNs AudioSet CNN14.
"""

from fractions import Fraction
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as aF
from tqdm import tqdm

from .panns import PANNsCNN14, WavegramCNN14, load_model
from .spectrogram import (
    audio_to_stft,
    griffin_lim_refine,
    plot_spectrogram_comparison,
    stft_to_audio,
)


def load_audio(file_path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """
    Robust audio file reader supporting WAV, FLAC, OGG, MP3, M4A, AAC, etc.
    Attempts soundfile first. If soundfile cannot decode the format (e.g. M4A/AAC),
    transparently falls back to FFmpeg (via system ffmpeg or imageio-ffmpeg).
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {file_path}")

    # 1. Attempt standard soundfile read
    try:
        data, sr = sf.read(str(file_path))
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        return data, sr
    except Exception as sf_err:
        # 2. Fall back to FFmpeg decoding (required for M4A, AAC, MP4, etc.)
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                ffmpeg_bin = None

        if ffmpeg_bin:
            try:
                cmd = [
                    ffmpeg_bin,
                    "-v", "error",
                    "-i", str(file_path),
                    "-vn",
                    "-f", "wav",
                    "pipe:1",
                ]
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                data, sr = sf.read(io.BytesIO(proc.stdout))
                if data.ndim == 1:
                    data = data.reshape(-1, 1)
                return data, sr
            except Exception as ffmpeg_err:
                raise RuntimeError(
                    f"Failed to decode audio file '{file_path}'. "
                    f"SoundFile error: {sf_err}; FFmpeg error: {ffmpeg_err}"
                ) from ffmpeg_err

        raise RuntimeError(
            f"Failed to load audio from '{file_path}': {sf_err}. "
            "Install FFmpeg or ensure imageio-ffmpeg is installed to decode formats like M4A/AAC."
        ) from sf_err


def parse_f0(f0: Union[str, float, int]) -> float:
    """
    Parses a fundamental frequency in Hz or a musical note name (e.g. 'A2', 'C3', 'F#4', 'Bb3', 110.0).
    Uses standard A4 = 440 Hz tuning.
    """
    if isinstance(f0, (int, float)):
        val = float(f0)
        if val <= 0.0:
            raise ValueError(f"Fundamental frequency must be positive, got {f0}")
        return val

    try:
        val = float(f0)
        if val <= 0.0:
            raise ValueError(f"Fundamental frequency must be positive, got {f0}")
        return val
    except ValueError as e:
        if "must be positive" in str(e):
            raise

    note_names = {
        "C": 0, "C#": 1, "DB": 1,
        "D": 2, "D#": 3, "EB": 3,
        "E": 4,
        "F": 5, "F#": 6, "GB": 6,
        "G": 7, "G#": 8, "AB": 8,
        "A": 9, "A#": 10, "BB": 10,
        "B": 11,
    }
    s = str(f0).strip().upper()
    match = re.match(r"^([A-G][#B]?)(-?\d+)$", s)
    if not match:
        raise ValueError(
            f"Invalid fundamental frequency or note name: '{f0}'. "
            f"Expected a number in Hz (e.g. 110.0) or note name (e.g. 'A2', 'C3', 'F#4')."
        )
    note_str, oct_str = match.groups()
    semitone = note_names[note_str]
    octave = int(oct_str)
    # MIDI note: C4 is 60, A4 is 69
    midi = (octave + 1) * 12 + semitone
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def build_spectral_mask(
    samples: int,
    sample_rate: int,
    freq_scale: str = "linear",
    f0: Union[str, float, int] = "A2",
    freq_cutoff: Optional[float] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, dict]:
    """
    Constructs a frequency-domain gradient conditioning mask to shape the sonic character:
    - 'linear': Wideband response with an optional high-frequency shelf (default cutoff: 8000 Hz).
    - 'log': Logarithmic / pink-noise spectral tilt (1/f^0.75) with a smooth rolloff shelf (default cutoff: 4500 Hz).
             Emphasizes warm musical body (100-3000 Hz) and suppresses harsh high-frequency noise.
    - 'harmonic': Harmonic comb resonator locked to integer multiples (k * f0) of a fundamental pitch.
                  Eliminates inharmonic metallic discordance and forces neural hallucinations into
                  rich, musical, consonant overtones (chords, tuned bells, formant synthesis).
    """
    freqs = torch.fft.rfftfreq(samples, d=1.0 / sample_rate, device=device)
    scale = freq_scale.lower().strip()
    meta = {"freq_scale": scale}

    if scale == "harmonic":
        f0_val = parse_f0(f0)
        cutoff = 5000.0 if freq_cutoff is None else float(freq_cutoff)
        if cutoff <= 0.0:
            raise ValueError(f"freq_cutoff must be positive, got {cutoff}")
        if f0_val >= sample_rate / 2:
            raise ValueError(f"f0 ({f0_val:.2f} Hz) must be below Nyquist ({sample_rate / 2:.0f} Hz).")
        if cutoff < f0_val:
            raise ValueError(f"freq_cutoff ({cutoff} Hz) must be >= f0 ({f0_val:.2f} Hz) for harmonic scale.")
        meta["f0"] = f0_val
        meta["freq_cutoff"] = cutoff
        sigma = max(2.0, min(6.0, 0.035 * f0_val))
        mask = torch.zeros_like(freqs)
        max_k = min(int(cutoff / f0_val) + 1, int((sample_rate / 2) / f0_val) + 1)
        for k in range(1, max_k):
            harm_f = k * f0_val
            weight = 1.0 / (k ** 0.5)
            mask += weight * torch.exp(-0.5 * ((freqs - harm_f) / sigma) ** 2)
        mask = mask / (mask.max() + 1e-8)
        mask = torch.clamp((mask - 0.02) / 0.98, min=0.0) ** 1.5
        shelf = torch.sigmoid((cutoff - freqs) / (cutoff * 0.05 + 50.0))
        mask = mask * shelf
        mask = mask / (mask.max() + 1e-8)
        return mask, meta

    elif scale == "log":
        cutoff = 4500.0 if freq_cutoff is None else float(freq_cutoff)
        if cutoff <= 0.0:
            raise ValueError(f"freq_cutoff must be positive, got {cutoff}")
        meta["freq_cutoff"] = cutoff
        tilt = 1.0 / (torch.clamp(freqs, min=60.0) / 200.0) ** 0.75
        shelf = torch.sigmoid((cutoff - freqs) / (cutoff * 0.08 + 50.0))
        mask = tilt * shelf
        mask = mask / (mask.max() + 1e-8)
        return mask, meta

    elif scale == "linear":
        cutoff = 8000.0 if freq_cutoff is None else float(freq_cutoff)
        if cutoff <= 0.0:
            raise ValueError(f"freq_cutoff must be positive, got {cutoff}")
        meta["freq_cutoff"] = cutoff
        shelf = torch.sigmoid((cutoff - freqs) / (cutoff * 0.08 + 50.0))
        mask = shelf / (shelf.max() + 1e-8)
        return mask, meta

    else:
        raise ValueError(
            f"Unsupported freq_scale: '{freq_scale}'. Valid options are: 'linear', 'log', 'harmonic'."
        )


def phase_continuity_loss(stft_real: torch.Tensor, stft_imag: torch.Tensor) -> torch.Tensor:
    """
    Second-order inter-frame phase continuity penalty (instantaneous frequency smoothness).
    Measures consistency between consecutive frame-to-frame phase advances, which vanishes
    for steady sinusoids at any frequency (including off-bin pitches and window sidelobes)
    while penalizing random frame-to-frame phase flutter.
    stft_real, stft_imag: (batch, channels, time_frames, freq_bins)
    """
    if stft_real.shape[2] < 3:
        return torch.tensor(0.0, device=stft_real.device)

    r0, i0 = stft_real[:, :, :-1, :], stft_imag[:, :, :-1, :]
    r1, i1 = stft_real[:, :, 1:, :], stft_imag[:, :, 1:, :]
    pr = r1 * r0 + i1 * i0
    pi_ = i1 * r0 - r1 * i0

    pr0, pi0 = pr[:, :, :-1, :], pi_[:, :, :-1, :]
    pr1, pi1 = pr[:, :, 1:, :], pi_[:, :, 1:, :]
    re_acc = pr1 * pr0 + pi1 * pi0
    mag0 = torch.sqrt(pr0.pow(2) + pi0.pow(2) + 1e-12)
    mag1 = torch.sqrt(pr1.pow(2) + pi1.pow(2) + 1e-12)
    mag_prod = mag0 * mag1
    cos_err = re_acc / (mag_prod + 1e-8)
    return ((1.0 - cos_err) * mag_prod).sum() / (mag_prod.sum() + 1e-8)


def _apply_phase_mode(wave: torch.Tensor, phase_mode: str) -> torch.Tensor:
    """Applies optional Griffin-Lim phase reconstruction to a (channels, samples) waveform."""
    if phase_mode == "original":
        return wave
    if phase_mode not in ("hybrid", "griffin-lim"):
        raise ValueError(
            f"Unsupported phase_mode: '{phase_mode}'. Valid options are: 'original', 'hybrid', 'griffin-lim'."
        )
    mag, phase = audio_to_stft(wave.unsqueeze(0), n_fft=1024, hop_length=256)
    refined_phase = griffin_lim_refine(
        mag,
        n_fft=1024,
        hop_length=256,
        num_iters=16 if phase_mode == "hybrid" else 24,
        init_phase=phase if phase_mode == "hybrid" else None,
        length=wave.shape[-1],
    )
    return stft_to_audio(
        mag,
        refined_phase,
        n_fft=1024,
        hop_length=256,
        length=wave.shape[-1],
    ).squeeze(0)


def _compute_chunk_windows(
    total_samples: int,
    chunk_samples: Optional[int],
    overlap_samples: int,
) -> List[Tuple[int, int, float]]:
    """
    Splits [0, total_samples) into balanced windows (win_start, win_end, loss_weight)
    so per-chunk backward passes bound activation VRAM on long inputs.
    """
    if chunk_samples is None or total_samples <= chunk_samples:
        return [(0, total_samples, 1.0)]

    n_chunks = int(np.ceil(total_samples / chunk_samples))
    boundaries = np.linspace(0, total_samples, n_chunks + 1, dtype=int)
    half_ov = overlap_samples // 2
    windows: List[Tuple[int, int, float]] = []
    for c in range(n_chunks):
        core_start, core_end = int(boundaries[c]), int(boundaries[c + 1])
        win_start = max(0, core_start - half_ov)
        win_end = min(total_samples, core_end + half_ov)
        weight = (core_end - core_start) / float(total_samples)
        windows.append((win_start, win_end, weight))
    return windows


class AudioDeleriumEngine:
    """
    Executes differentiable audio-native DeepDreaming via PANNs CNN14 on audio waveforms.
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    def dream(
        self,
        input_audio_path: Union[str, Path],
        output_dir: Union[str, Path],
        target_class: Optional[Union[str, int]] = None,
        layer: Optional[str] = None,
        layer_schedule: Optional[Union[List[str], str]] = None,
        channel: Optional[int] = None,
        model_type: str = "wavegram",
        speed: float = 1.0,
        freq_scale: str = "linear",
        f0: Union[str, float, int] = "A2",
        freq_cutoff: Optional[float] = None,
        phase_mode: str = "original",
        phase_weight: float = 0.5,
        dream_weight: float = 1.0,
        content_weight: float = 0.05,
        smooth_weight: float = 2.0,
        orig_mix: float = 1.0,
        init_noise: bool = False,
        use_jitter: bool = True,
        chunk_seconds: Optional[float] = 20.0,
        num_steps: int = 30,
        lr: Optional[float] = None,
        load_pretrained: bool = True,
    ) -> Path:
        """
        Differentiable Audio DeepDream using PANNs (Wavegram-CNN14 or standard CNN14).
        Directly optimizes the audio waveform to maximize class probability, layer activations,
        or a multi-stage layer schedule.
        """
        input_audio_path = Path(input_audio_path).resolve()
        if not input_audio_path.exists():
            raise FileNotFoundError(f"Input audio file not found: {input_audio_path}")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if phase_mode not in ("original", "hybrid", "griffin-lim"):
            raise ValueError(
                f"Unsupported phase_mode: '{phase_mode}'. Valid options are: 'original', 'hybrid', 'griffin-lim'."
            )

        audio_data, orig_sr = load_audio(input_audio_path)
        orig_waveform_np = audio_data.copy()
        orig_samples = orig_waveform_np.shape[0]

        # Varispeed scale factor: > 1.0 speeds up, < 1.0 slows down (negative values <= -1.0 like -3 mean 1/3)
        speed_val = float(speed)
        if speed_val == 0.0:
            raise ValueError(f"Speed factor cannot be zero, got {speed}")
        elif -1.0 < speed_val < 0.0:
            raise ValueError(
                f"Negative speed shorthand must be <= -1.0 (e.g. -2 for 0.5x), got {speed}. "
                "Use positive values < 1.0 directly."
            )
        elif speed_val < 0.0:
            speed_factor = 1.0 / abs(speed_val)
        else:
            speed_factor = speed_val

        # Resample to 32 kHz using a denominator-bounded rational ratio to avoid coprime polyphase stalls
        target_sr = 32000
        wave_t = torch.from_numpy(audio_data.T.astype(np.float32)).to(self.device)
        ratio = target_sr / (orig_sr * speed_factor)
        resample_frac = Fraction(ratio).limit_denominator(512)
        up_freq, down_freq = resample_frac.numerator, resample_frac.denominator
        if up_freq == 0 or down_freq == 0:
            raise ValueError(f"Speed factor {speed} is out of valid resampling range for {orig_sr} Hz audio.")
        if up_freq != down_freq:
            wave_32k = aF.resample(wave_t, orig_freq=down_freq, new_freq=up_freq)
        else:
            wave_32k = wave_t
        del wave_t

        if chunk_seconds is not None and chunk_seconds > 0:
            if chunk_seconds < 2.0:
                raise ValueError(f"chunk_seconds must be >= 2.0 (or 0/None to disable), got {chunk_seconds}")
            chunk_samples: Optional[int] = int(round(chunk_seconds * target_sr))
        else:
            chunk_samples = None

        # Initialize AudioSet model: Wavegram-CNN14 (raw waveform) or CNN14 (spectrogram)
        panns = load_model(
            model_name=model_type,
            sample_rate=target_sr,
            load_pretrained=load_pretrained,
            device=self.device,
        )

        # Default learning rate per architecture if not explicitly provided
        if lr is None:
            lr = 0.001 if isinstance(panns, WavegramCNN14) else 0.005

        if channel is not None and channel < 0:
            raise ValueError(f"Channel index must be non-negative, got {channel}")

        if target_class is None and layer is None and layer_schedule is None and channel is None:
            target_class = "Synthesizer"

        if channel is not None and layer is None and layer_schedule is None:
            if target_class is not None:
                raise ValueError(
                    "Cannot specify both 'target_class' and 'channel' without a 'layer' or 'layer_schedule'."
                )
            layer = "conv_block3" if isinstance(panns, PANNsCNN14) else "pre_block2"

        # Parse layer schedule / target progression
        raw_items: List[str] = []
        if layer_schedule is not None:
            if isinstance(layer_schedule, str):
                raw_items = [x.strip() for x in layer_schedule.split(",") if x.strip()]
            else:
                raw_items = [str(x).strip() for x in layer_schedule if str(x).strip()]
        elif layer and "," in layer:
            raw_items = [x.strip() for x in layer.split(",") if x.strip()]
        elif layer:
            raw_items = [layer.strip()]
        elif target_class is not None:
            raw_items = ["class"]

        if not raw_items:
            raise ValueError("No target layer, schedule, or class specified for dreaming.")

        if target_class is not None and (layer is not None or layer_schedule is not None):
            has_class_stage = any(item.lower() in ("class", "target_class") for item in raw_items)
            if not has_class_stage:
                raise ValueError(
                    "Cannot specify 'target_class' alongside 'layer' or a 'layer_schedule' that lacks a 'class' stage. "
                    "Include 'class' in layer_schedule or omit 'target_class'."
                )

        valid_layers = set(panns.VALID_LAYERS)

        parsed_schedule: List[Dict[str, Any]] = []
        default_cls_target = target_class if target_class is not None else "Synthesizer"

        def _make_class_stage(raw_item: str, cls_target: Union[str, int]) -> Dict[str, Any]:
            idx = panns.get_class_index(cls_target)
            name = panns.labels.get(idx, str(idx))
            return {
                "raw": raw_item,
                "type": "class",
                "layer_name": None,
                "class_idx": idx,
                "class_name": name,
                "display": f"class:{name}",
            }

        for item in raw_items:
            item_lower = item.lower()
            if item_lower in ("class", "target_class"):
                parsed_schedule.append(_make_class_stage(item, default_cls_target))
            elif item_lower.startswith("class:"):
                parsed_schedule.append(_make_class_stage(item, item.split(":", 1)[1].strip()))
            elif item in valid_layers:
                parsed_schedule.append({
                    "raw": item,
                    "type": "layer",
                    "layer_name": item,
                    "class_idx": None,
                    "class_name": None,
                    "display": item,
                })
            else:
                try:
                    parsed_schedule.append(_make_class_stage(item, item))
                except Exception:
                    raise ValueError(
                        f"Unrecognized target '{item}' in layer schedule. "
                        f"Valid options for {panns.__class__.__name__} are: "
                        f"{sorted(list(valid_layers))}, 'class', or an AudioSet class name/id."
                    )

        if channel is not None and not any(s["type"] == "layer" for s in parsed_schedule):
            raise ValueError("Cannot specify 'channel' when targeting only AudioSet classes.")

        primary_class_name = next(
            (s["class_name"] for s in parsed_schedule if s["type"] == "class"), None
        )
        primary_class_idx = next(
            (s["class_idx"] for s in parsed_schedule if s["type"] == "class"), None
        )
        primary_layer = next(
            (s["layer_name"] for s in parsed_schedule if s["type"] == "layer"), None
        )

        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if num_steps < len(parsed_schedule):
            raise ValueError(
                f"num_steps ({num_steps}) must be >= number of schedule stages ({len(parsed_schedule)}) "
                "so every stage executes at least once."
            )

        seed_32k = torch.randn_like(wave_32k) * 0.05 if init_noise else wave_32k.clone()
        param = nn.Parameter(seed_32k.clone())
        optimizer = torch.optim.AdamW([param], lr=lr, weight_decay=1e-5)

        spectral_mask, mask_meta = build_spectral_mask(
            samples=wave_32k.shape[-1],
            sample_rate=target_sr,
            freq_scale=freq_scale,
            f0=f0,
            freq_cutoff=freq_cutoff,
            device=self.device,
        )

        phase_window = torch.hann_window(1024, periodic=True, device=self.device) if phase_weight > 0 else None
        overlap_samples = min(int(0.5 * target_sr), chunk_samples // 4) if chunk_samples else 0
        chunk_windows = _compute_chunk_windows(wave_32k.shape[-1], chunk_samples, overlap_samples)

        model_name_str = "Wavegram-CNN14 (Raw Waveform)" if isinstance(panns, WavegramCNN14) else "CNN14 (Spectrogram)"
        print(f"\n--- Running Audio DeepDream ({model_name_str}) ---")
        print(f"  Input: {input_audio_path.name}")
        if init_noise:
            print(f"  Initialization: Random Noise (pure hallucination from scratch)")

        if len(parsed_schedule) > 1:
            schedule_repr = " -> ".join([s["display"] for s in parsed_schedule])
            print(f"  Target Schedule ({len(parsed_schedule)} stages): {schedule_repr}")
            print(f"  Stage Allocation: {num_steps} total steps (~{max(1, num_steps // len(parsed_schedule))} steps/stage)")
        else:
            s0 = parsed_schedule[0]
            if s0["type"] == "class":
                print(f"  Target AudioSet Class: [{s0['class_idx']}] {s0['class_name']}")
            elif s0["type"] == "layer":
                if channel is not None:
                    print(f"  Target Feature Channel: {s0['layer_name']} (channel {channel})")
                else:
                    print(f"  Target Layer Energy: {s0['layer_name']} (all channels)")

        scale_info = f"Scale: {freq_scale}"
        if freq_scale.lower() == "harmonic":
            scale_info += f" (f0: {mask_meta['f0']:.2f} Hz, cutoff: {mask_meta['freq_cutoff']:.0f} Hz)"
        elif mask_meta.get("freq_cutoff"):
            scale_info += f" (cutoff: {mask_meta['freq_cutoff']:.0f} Hz)"
        print(f"  Sonic Profile: {scale_info}")
        speed_str = f"{speed_factor:.2f}x"
        if speed_factor != 1.0:
            speed_str += f" ({'sped up' if speed_factor > 1.0 else 'slowed down'} during dreaming)"
        if speed_val < 0:
            speed_str += f" [negative factor {speed_val} -> {speed_factor:.3f}x ({abs(speed_val):.1f}x slower)]"
        print(f"  Time Scale (Varispeed): {speed_str}")
        print(f"  Phase Management: Mode: '{phase_mode}', Continuity Weight: {phase_weight}")
        if len(chunk_windows) > 1:
            print(f"  Memory Chunking: {len(chunk_windows)} windows (~{chunk_seconds:.1f}s each, gradient-accumulated)")
        print(f"  Steps: {num_steps}, LR: {lr}, Content Weight: {content_weight}, Orig Mix: {orig_mix}")

        pbar = tqdm(range(num_steps), desc="Dreaming Audio")

        for step in pbar:
            optimizer.zero_grad(set_to_none=True)

            # Temporal jitter: random time roll prevents stationary high-frequency phase shortcuts
            if use_jitter:
                shift = np.random.randint(-320, 320)
                jittered = torch.roll(param, shifts=shift, dims=-1)
            else:
                jittered = param

            # Mono downmix for evaluation so multi-channel audio receives coherent gradients
            mono = jittered.mean(dim=0, keepdim=True) if jittered.shape[0] > 1 else jittered

            stage_idx = min(int(step * len(parsed_schedule) / num_steps), len(parsed_schedule) - 1)
            active_stage = parsed_schedule[stage_idx]
            active_layer = active_stage["layer_name"] if active_stage["type"] == "layer" else None

            metrics = {"stage": active_stage["display"]}
            total_dream_val = 0.0
            prob_val = 0.0
            energy_val = 0.0
            energy_key = None
            phase_err_val = 0.0

            for win_start, win_end, chunk_weight in chunk_windows:
                chunk_mono = mono[:, win_start:win_end]
                out = panns(chunk_mono, target_layer=active_layer)

                chunk_dream_loss = torch.tensor(0.0, device=self.device)
                if active_stage["type"] == "class":
                    st_class_idx = active_stage["class_idx"]
                    logit = out["logits"][:, st_class_idx]
                    prob = out["clipwise_output"][:, st_class_idx]
                    # Maximize unnormalized logit to prevent gradient explosion
                    chunk_dream_loss = -logit.mean()
                    prob_val += prob.mean().item() * chunk_weight

                elif active_stage["type"] == "layer" and "target_activation" in out:
                    act = out["target_activation"]
                    if channel is not None:
                        num_channels = act.shape[1]
                        if not (0 <= channel < num_channels):
                            raise ValueError(
                                f"Channel index {channel} out of bounds for layer '{active_layer}' "
                                f"(has {num_channels} channels, valid range: 0-{num_channels - 1})"
                            )
                        chan_act = act[:, channel, ...]
                        energy_mean = chan_act.pow(2).mean()
                        chunk_dream_loss = -energy_mean * 0.1
                        energy_val += energy_mean.item() * chunk_weight
                        energy_key = "chan_energy"
                    else:
                        energy_mean = act.pow(2).mean()
                        chunk_dream_loss = -energy_mean * 0.1
                        energy_val += energy_mean.item() * chunk_weight
                        energy_key = "energy"

                chunk_phase_loss = torch.tensor(0.0, device=self.device)
                if phase_weight > 0:
                    if "stft_real" in out and "stft_imag" in out:
                        r, i = out["stft_real"], out["stft_imag"]
                    else:
                        phase_stft = torch.stft(
                            chunk_mono.reshape(1, -1),
                            n_fft=1024,
                            hop_length=320,
                            window=phase_window,
                            center=True,
                            pad_mode="reflect",
                            return_complex=True,
                        ).unsqueeze(1).transpose(2, 3)
                        r, i = phase_stft.real, phase_stft.imag
                    l_phase = phase_continuity_loss(r, i)
                    chunk_phase_loss = phase_weight * l_phase
                    phase_err_val += l_phase.item() * chunk_weight

                chunk_total = (dream_weight * chunk_dream_loss + chunk_phase_loss) * chunk_weight
                if chunk_total.requires_grad:
                    chunk_total.backward()
                total_dream_val += chunk_total.item()

            del jittered, mono

            if active_stage["type"] == "class":
                metrics["prob"] = f"{prob_val:.3f}"
            elif energy_key is not None:
                metrics[energy_key] = f"{energy_val:.2f}"
            if phase_weight > 0:
                metrics["phase_err"] = f"{phase_err_val:.3f}"

            if init_noise:
                loss_content = torch.tensor(0.0, device=self.device)
            else:
                loss_content = F.mse_loss(param, seed_32k)
            diff_samples = torch.abs(param[:, 1:] - param[:, :-1]).mean()
            dc_offset = param.mean(dim=-1).pow(2).mean()

            loss_reg = (
                content_weight * 50.0 * loss_content
                + smooth_weight * diff_samples
                + 1.0 * dc_offset
            )
            if loss_reg.requires_grad:
                loss_reg.backward()

            total_loss_val = total_dream_val + loss_reg.item()

            # Gradient spectral conditioning (linear, log pink-tilt, or harmonic overtone grid)
            if param.grad is not None:
                g_fft = torch.fft.rfft(param.grad, dim=-1)
                g_fft = g_fft * spectral_mask
                with torch.no_grad():
                    param.grad.copy_(torch.fft.irfft(g_fft, n=param.grad.shape[-1], dim=-1))

            torch.nn.utils.clip_grad_norm_([param], 1.0)
            optimizer.step()

            with torch.no_grad():
                param.clamp_(-1.0, 1.0)

            pbar.set_postfix({"loss": f"{total_loss_val:.4f}", **metrics})

        # Release optimizer/mask memory before post-optimization resampling
        del optimizer, spectral_mask
        param.grad = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Resample back to original sample rate and duration (inverse varispeed restoration)
        with torch.no_grad():
            if up_freq != down_freq:
                dreamed_wave = aF.resample(param.detach(), orig_freq=up_freq, new_freq=down_freq)
                seed_wave = aF.resample(seed_32k, orig_freq=up_freq, new_freq=down_freq)
            else:
                dreamed_wave = param.detach()
                seed_wave = seed_32k

            if dreamed_wave.shape[-1] > orig_samples:
                dreamed_wave = dreamed_wave[..., :orig_samples]
                seed_wave = seed_wave[..., :orig_samples]
            elif dreamed_wave.shape[-1] < orig_samples:
                dreamed_wave = F.pad(dreamed_wave, (0, orig_samples - dreamed_wave.shape[-1]))
                seed_wave = F.pad(seed_wave, (0, orig_samples - seed_wave.shape[-1]))

            # Isolate the dream delta prior to phase reconstruction so Griffin-Lim never leaks carrier energy
            diff_wave = dreamed_wave - seed_wave
            residual_wave = _apply_phase_mode(diff_wave, phase_mode)

            if orig_mix == 1.0:
                output_wave_t = _apply_phase_mode(dreamed_wave, phase_mode)
            elif orig_mix == 0.0:
                output_wave_t = residual_wave
            else:
                carrier_t = (
                    seed_wave
                    if init_noise
                    else torch.from_numpy(orig_waveform_np.T.astype(np.float32)).to(self.device)
                )
                output_wave_t = _apply_phase_mode(orig_mix * carrier_t + diff_wave, phase_mode)

        carrier_np = seed_wave.cpu().numpy().T if init_noise else orig_waveform_np
        residual_np = residual_wave.cpu().numpy().T
        res_peak = np.abs(residual_np).max()
        if res_peak > 1e-6:
            residual_np = (residual_np / res_peak) * 0.95
        residual_wav = output_dir / "dream_residual.wav"
        sf.write(str(residual_wav), residual_np, orig_sr, subtype="PCM_16")
        if init_noise:
            print(f"Saved isolated dream residual (zero initial noise) to: {residual_wav}")
        else:
            print(f"Saved isolated dream residual (zero original audio) to: {residual_wav}")

        dreamed_wave_np = output_wave_t.cpu().numpy().T
        peak = np.abs(dreamed_wave_np).max()
        if orig_mix == 0.0:
            if peak > 1e-6:
                dreamed_wave_np = (dreamed_wave_np / peak) * 0.95
        elif peak > 0.95:
            dreamed_wave_np = (dreamed_wave_np / peak) * 0.95

        output_wav = output_dir / "dreamed_audio.wav"
        sf.write(str(output_wav), dreamed_wave_np, orig_sr, subtype="PCM_16")
        print(f"\nSaved dreamed audio to: {output_wav}")

        output_plot = output_dir / "spectrogram_comparison.png"
        if len(parsed_schedule) > 1:
            sched_str = " -> ".join([s["display"] for s in parsed_schedule])
            plot_title = f"Audio DeepDream ({model_name_str} Schedule: {sched_str} [{freq_scale}])"
        else:
            s0 = parsed_schedule[0]
            target_str = f"[{s0['class_idx']}] {s0['class_name']}" if s0["type"] == "class" else s0["layer_name"]
            plot_title = f"Audio DeepDream ({model_name_str}: {target_str} [{freq_scale}])"
        plot_spectrogram_comparison(
            orig_waveform=carrier_np,
            dreamed_waveform=dreamed_wave_np,
            sr=orig_sr,
            output_path=output_plot,
            title=plot_title,
        )
        print(f"Saved spectrogram comparison plot to: {output_plot}")

        summary = {
            "mode": "audio_native_panns_dream",
            "model_type": "wavegram" if isinstance(panns, WavegramCNN14) else "cnn14",
            "target_schedule": [s["display"] for s in parsed_schedule],
            "layer_schedule": [s["raw"] for s in parsed_schedule],
            "target_class": primary_class_name,
            "target_class_idx": primary_class_idx,
            "target_layer": primary_layer if len(parsed_schedule) == 1 else None,
            "target_channel": channel,
            "freq_scale": freq_scale,
            "f0": mask_meta.get("f0"),
            "freq_cutoff": mask_meta.get("freq_cutoff"),
            "phase_mode": phase_mode,
            "phase_weight": phase_weight,
            "speed": speed,
            "speed_factor": speed_factor,
            "sample_rate": orig_sr,
            "steps": num_steps,
            "chunk_seconds": chunk_seconds if len(chunk_windows) > 1 else None,
            "orig_mix": orig_mix,
            "init_noise": init_noise,
            "files": {
                "dreamed_audio": str(output_wav),
                "spectrogram_plot": str(output_plot),
                "dream_residual": str(residual_wav),
            },
        }
        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return output_wav
