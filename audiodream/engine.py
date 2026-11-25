"""
Audio DeepDream Engine:
Audio-Native Neural Synthesis & Activation Maximization via PANNs AudioSet CNN14.
"""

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
        return float(f0)

    try:
        return float(f0)
    except ValueError:
        pass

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
        meta["freq_cutoff"] = cutoff
        tilt = 1.0 / (torch.clamp(freqs, min=60.0) / 200.0) ** 0.75
        shelf = torch.sigmoid((cutoff - freqs) / (cutoff * 0.08 + 50.0))
        mask = tilt * shelf
        mask = mask / (mask.max() + 1e-8)
        return mask, meta

    elif scale == "linear":
        cutoff = 8000.0 if freq_cutoff is None else float(freq_cutoff)
        meta["freq_cutoff"] = cutoff
        shelf = torch.sigmoid((cutoff - freqs) / (cutoff * 0.08 + 50.0))
        mask = shelf / (shelf.max() + 1e-8)
        return mask, meta

    else:
        raise ValueError(
            f"Unsupported freq_scale: '{freq_scale}'. Valid options are: 'linear', 'log', 'harmonic'."
        )


class AudioDreamEngine:
    """
    Executes differentiable audio-native DeepDreaming via PANNs CNN14 on audio waveforms.
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device

    def dream(
        self,
        input_audio_path: Union[str, Path],
        output_dir: Union[str, Path],
        target_class: Optional[Union[str, int]] = "Synthesizer",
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
        use_grad_filter: bool = True,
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

        audio_data, orig_sr = load_audio(input_audio_path)
        orig_waveform_np = audio_data.copy()
        orig_samples = orig_waveform_np.shape[0]

        # Varispeed scale factor: > 1.0 speeds up, < 1.0 slows down (negative values like -3 interpreted as 3x slower, i.e. 1/3)
        speed_val = float(speed)
        if speed_val == 0.0:
            raise ValueError(f"Speed factor cannot be zero, got {speed}")
        elif speed_val < 0.0:
            speed_factor = 1.0 / abs(speed_val)
        else:
            speed_factor = speed_val

        # Resample to 32 kHz for PANNs: wave_t has shape (channels, samples)
        # Using varispeed: speed_factor > 1 compresses duration; speed_factor < 1 expands duration.
        target_sr = 32000
        wave_t = torch.from_numpy(audio_data.T.astype(np.float32)).to(self.device)
        f_in = int(round(orig_sr * speed_factor))
        f_out = target_sr
        if f_in != f_out:
            wave_32k = aF.resample(wave_t, orig_freq=f_in, new_freq=f_out)
        else:
            wave_32k = wave_t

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

        # If channel specified without layer or schedule, default to mid-level layer
        if channel is not None and layer is None and layer_schedule is None:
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
        else:
            raw_items = ["conv_block3" if isinstance(panns, PANNsCNN14) else "pre_block2"]

        if not raw_items:
            raise ValueError("No target layer, schedule, or class specified for dreaming.")

        # Determine valid layer names for current model
        if isinstance(panns, WavegramCNN14):
            valid_layers = {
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
            }
        else:
            valid_layers = {
                "conv_block1",
                "conv_block2",
                "conv_block3",
                "conv_block4",
                "conv_block5",
                "conv_block6",
                "fc1",
            }

        parsed_schedule: List[Dict[str, Any]] = []
        default_cls_target = target_class if target_class is not None else "Synthesizer"

        for item in raw_items:
            item_lower = item.lower()
            if item_lower in ("class", "target_class"):
                idx = panns.get_class_index(default_cls_target)
                name = panns.labels.get(idx, str(idx))
                parsed_schedule.append({
                    "raw": item,
                    "type": "class",
                    "layer_name": None,
                    "class_idx": idx,
                    "class_name": name,
                    "display": f"class:{name}",
                })
            elif item_lower.startswith("class:"):
                cls_sub = item.split(":", 1)[1].strip()
                idx = panns.get_class_index(cls_sub)
                name = panns.labels.get(idx, str(idx))
                parsed_schedule.append({
                    "raw": item,
                    "type": "class",
                    "layer_name": None,
                    "class_idx": idx,
                    "class_name": name,
                    "display": f"class:{name}",
                })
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
                # Try resolving as AudioSet class
                try:
                    idx = panns.get_class_index(item)
                    name = panns.labels.get(idx, str(idx))
                    parsed_schedule.append({
                        "raw": item,
                        "type": "class",
                        "layer_name": None,
                        "class_idx": idx,
                        "class_name": name,
                        "display": f"class:{name}",
                    })
                except Exception:
                    raise ValueError(
                        f"Unrecognized target '{item}' in layer schedule. "
                        f"Valid options for {panns.__class__.__name__} are: "
                        f"{sorted(list(valid_layers))}, 'class', or an AudioSet class name/id."
                    )

        # Primary references for summary
        primary_class_name = None
        primary_class_idx = None
        for s in parsed_schedule:
            if s["type"] == "class":
                primary_class_name = s["class_name"]
                primary_class_idx = s["class_idx"]
                break

        primary_layer = None
        for s in parsed_schedule:
            if s["type"] == "layer":
                primary_layer = s["layer_name"]
                break

        # Waveform parameterization: from input audio or from pure noise
        if init_noise:
            seed_32k = torch.randn_like(wave_32k) * 0.05
            param = nn.Parameter(seed_32k.clone())
        else:
            seed_32k = wave_32k.clone()
            param = nn.Parameter(seed_32k.clone())
        optimizer = torch.optim.AdamW([param], lr=lr, weight_decay=1e-5)

        # Frequency scale conditioning: shapes sonic character (linear, log/pink-tilt, or harmonic overtone grid)
        spectral_mask, mask_meta = build_spectral_mask(
            samples=wave_32k.shape[-1],
            sample_rate=target_sr,
            freq_scale=freq_scale,
            f0=f0,
            freq_cutoff=freq_cutoff,
            device=self.device,
        )

        # Precompute phase rotation coefficients for phase continuity regularizer (513 bins for n_fft=1024)
        k_bins = torch.arange(513, device=self.device).float()
        rot_bins = -2.0 * np.pi * 5.0 * k_bins / 16.0
        phase_cos_rot = torch.cos(rot_bins).view(1, 1, 1, 513)
        phase_sin_rot = torch.sin(rot_bins).view(1, 1, 1, 513)

        # 1D low-pass kernel fallback (used if spectral_mask is disabled)
        kernel_size = 15
        sigma = 3.0
        k = torch.arange(kernel_size, device=self.device).float() - kernel_size // 2
        grad_kernel = torch.exp(-0.5 * (k / sigma) ** 2)
        grad_kernel = (grad_kernel / grad_kernel.sum()).view(1, 1, -1)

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

            # Determine active stage in layer schedule
            stage_idx = min(int(step * len(parsed_schedule) / num_steps), len(parsed_schedule) - 1)
            active_stage = parsed_schedule[stage_idx]
            active_layer = active_stage["layer_name"] if active_stage["type"] == "layer" else None

            out = panns(mono, target_layer=active_layer)

            loss_components = []
            metrics = {"stage": active_stage["display"]}

            if active_stage["type"] == "class":
                st_class_idx = active_stage["class_idx"]
                logit = out["logits"][:, st_class_idx]
                prob = out["clipwise_output"][:, st_class_idx]
                # Maximize unnormalized logit to prevent gradient explosion
                loss_class = -logit.mean()
                loss_components.append(loss_class)
                metrics["prob"] = f"{prob.mean().item():.3f}"

            elif active_stage["type"] == "layer":
                if "target_activation" in out:
                    act = out["target_activation"]
                    if channel is not None:
                        num_channels = act.shape[1]
                        if len(parsed_schedule) == 1 and not (0 <= channel < num_channels):
                            raise ValueError(
                                f"Channel index {channel} out of bounds for layer '{active_layer}' "
                                f"(has {num_channels} channels, valid range: 0-{num_channels - 1})"
                            )
                        if 0 <= channel < num_channels:
                            chan_act = act[:, channel, ...]
                            loss_layer = -chan_act.pow(2).mean() * 0.1
                            loss_components.append(loss_layer)
                            metrics["chan_energy"] = f"{chan_act.pow(2).mean().item():.2f}"
                        else:
                            loss_layer = -act.pow(2).mean() * 0.1
                            loss_components.append(loss_layer)
                            metrics["energy"] = f"{act.pow(2).mean().item():.2f}"
                    else:
                        loss_layer = -act.pow(2).mean() * 0.1
                        loss_components.append(loss_layer)
                        metrics["energy"] = f"{act.pow(2).mean().item():.2f}"

            # Phase continuity regularization: penalizes inter-frame phase flutter to eliminate bubbly vocoder artifact
            if phase_weight > 0 and "stft_real" in out and "stft_imag" in out:
                r, i = out["stft_real"], out["stft_imag"]
                r0, i0 = r[:, :, :-1, :], i[:, :, :-1, :]
                r1, i1 = r[:, :, 1:, :], i[:, :, 1:, :]

                prod_r = r1 * r0 + i1 * i0
                prod_i = i1 * r0 - r1 * i0

                z_r = prod_r * phase_cos_rot - prod_i * phase_sin_rot
                mag_prod = torch.sqrt((r0.pow(2) + i0.pow(2) + 1e-8) * (r1.pow(2) + i1.pow(2) + 1e-8))

                cos_err = z_r / (mag_prod + 1e-8)
                l_phase = ((1.0 - cos_err) * mag_prod).sum() / (mag_prod.sum() + 1e-8)
                loss_phase = phase_weight * l_phase
                loss_components.append(loss_phase)
                metrics["phase_err"] = f"{l_phase.item():.3f}"

            # Regularization:
            # 1. Content preservation: keeps original audio structure recognizable (only if not starting from noise)
            if init_noise:
                loss_content = torch.tensor(0.0, device=self.device)
            else:
                loss_content = F.mse_loss(param, seed_32k)
            # 2. Acoustic smoothness: penalizes sample jitter / high-frequency noise
            diff_samples = torch.abs(param[:, 1:] - param[:, :-1]).mean()
            # 3. Prevent DC drift
            dc_offset = torch.abs(param.mean())

            loss_reg = (
                content_weight * 50.0 * loss_content
                + smooth_weight * diff_samples
                + 1.0 * dc_offset
            )

            total_loss = dream_weight * sum(loss_components) + loss_reg
            total_loss.backward()

            # Gradient spectral conditioning (linear, log pink-tilt, or harmonic overtone grid)
            if spectral_mask is not None and param.grad is not None:
                g_fft = torch.fft.rfft(param.grad, dim=-1)
                g_fft = g_fft * spectral_mask
                param.grad.data.copy_(torch.fft.irfft(g_fft, n=param.grad.shape[-1], dim=-1))
            elif use_grad_filter and param.grad is not None:
                pad = kernel_size // 2
                g = F.pad(param.grad.unsqueeze(1), (pad, pad), mode="reflect")
                filtered_g = F.conv1d(g, grad_kernel).squeeze(1)
                param.grad.data.copy_(filtered_g)

            torch.nn.utils.clip_grad_norm_([param], 1.0)
            optimizer.step()

            # Soft clamp
            with torch.no_grad():
                param.clamp_(-1.0, 1.0)

            pbar.set_postfix({"loss": f"{total_loss.item():.4f}", **metrics})

        # Resample back to original sample rate and duration (inverse varispeed restoration)
        with torch.no_grad():
            if f_in != f_out:
                dreamed_wave = aF.resample(param.detach(), orig_freq=f_out, new_freq=f_in)
                seed_wave = aF.resample(seed_32k, orig_freq=f_out, new_freq=f_in)
            else:
                dreamed_wave = param.detach()
                seed_wave = seed_32k

            # Match original sample length on tensor level before post-processing
            if dreamed_wave.shape[-1] > orig_samples:
                dreamed_wave = dreamed_wave[..., :orig_samples]
                seed_wave = seed_wave[..., :orig_samples]
            elif dreamed_wave.shape[-1] < orig_samples:
                dreamed_wave = F.pad(dreamed_wave, (0, orig_samples - dreamed_wave.shape[-1]))
                seed_wave = F.pad(seed_wave, (0, orig_samples - seed_wave.shape[-1]))

            # Post-optimization phase refinement (Griffin-Lim)
            if phase_mode == "hybrid":
                mag, phase = audio_to_stft(dreamed_wave.unsqueeze(0), n_fft=1024, hop_length=256)
                refined_phase = griffin_lim_refine(
                    mag,
                    n_fft=1024,
                    hop_length=256,
                    num_iters=16,
                    init_phase=phase,
                    length=dreamed_wave.shape[-1],
                )
                dreamed_wave = stft_to_audio(
                    mag,
                    refined_phase,
                    n_fft=1024,
                    hop_length=256,
                    length=dreamed_wave.shape[-1],
                ).squeeze(0)
            elif phase_mode == "griffin-lim":
                mag, _ = audio_to_stft(dreamed_wave.unsqueeze(0), n_fft=1024, hop_length=256)
                refined_phase = griffin_lim_refine(
                    mag,
                    n_fft=1024,
                    hop_length=256,
                    num_iters=24,
                    init_phase=None,
                    length=dreamed_wave.shape[-1],
                )
                dreamed_wave = stft_to_audio(
                    mag,
                    refined_phase,
                    n_fft=1024,
                    hop_length=256,
                    length=dreamed_wave.shape[-1],
                ).squeeze(0)

        dreamed_wave_np = dreamed_wave.cpu().numpy().T
        seed_wave_np = seed_wave.cpu().numpy().T

        # Match original length exactly
        if dreamed_wave_np.shape[0] > orig_samples:
            dreamed_wave_np = dreamed_wave_np[:orig_samples]
            seed_wave_np = seed_wave_np[:orig_samples]
        elif dreamed_wave_np.shape[0] < orig_samples:
            pad = np.zeros(
                (orig_samples - dreamed_wave_np.shape[0], dreamed_wave_np.shape[1]),
                dtype=dreamed_wave_np.dtype,
            )
            dreamed_wave_np = np.vstack([dreamed_wave_np, pad])
            seed_wave_np = np.vstack([seed_wave_np, pad])

        # Save pure dream residual (isolated hallucination with original audio or noise completely subtracted)
        carrier_np = seed_wave_np if init_noise else orig_waveform_np
        residual_np = dreamed_wave_np - seed_wave_np
        res_peak = np.abs(residual_np).max()
        if res_peak > 0:
            residual_np = (residual_np / res_peak) * 0.95
        residual_wav = output_dir / "dream_residual.wav"
        sf.write(str(residual_wav), residual_np, orig_sr, subtype="PCM_16")
        if init_noise:
            print(f"Saved isolated dream residual (zero initial noise) to: {residual_wav}")
        else:
            print(f"Saved isolated dream residual (zero original audio) to: {residual_wav}")

        # Blend carrier audio according to orig_mix (0.0 = pure isolated dream, 1.0 = standard dream)
        if orig_mix != 1.0:
            diff_np = dreamed_wave_np - seed_wave_np
            dreamed_wave_np = orig_mix * carrier_np + diff_np
            blend_peak = np.abs(dreamed_wave_np).max()
            if blend_peak > 0:
                dreamed_wave_np = (dreamed_wave_np / blend_peak) * 0.95
        else:
            peak = np.abs(dreamed_wave_np).max()
            if peak > 0.95:
                dreamed_wave_np = (dreamed_wave_np / peak) * 0.95

        output_wav = output_dir / "dreamed_audio.wav"
        sf.write(str(output_wav), dreamed_wave_np, orig_sr, subtype="PCM_16")
        print(f"\nSaved dreamed audio to: {output_wav}")

        output_plot = output_dir / "spectrogram_comparison.png"
        if len(parsed_schedule) > 1:
            sched_str = " -> ".join([s["display"] for s in parsed_schedule])
            plot_title = f"Mode 2 Audio DeepDream ({model_name_str} Schedule: {sched_str} [{freq_scale}])"
        else:
            s0 = parsed_schedule[0]
            target_str = f"[{s0['class_idx']}] {s0['class_name']}" if s0["type"] == "class" else s0["layer_name"]
            plot_title = f"Mode 2 Audio DeepDream ({model_name_str}: {target_str} [{freq_scale}])"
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
            "orig_mix": orig_mix,
            "init_noise": init_noise,
            "files": {
                "dreamed_audio": str(output_wav),
                "spectrogram_plot": str(output_plot),
            },
        }
        if residual_wav:
            summary["files"]["dream_residual"] = str(residual_wav)
        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return output_wav

    # Backward-compatible alias
    dream_audio_native = dream
