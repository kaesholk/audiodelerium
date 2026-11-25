"""
Command-line interface for AudioDream.
Provides standalone CLI entry points for Differentiable Audio DeepDream (PANNs CNN14).
"""

import argparse
from pathlib import Path
import sys
import torch

from .engine import AudioDreamEngine


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        prog="audiodream",
        description="AudioDream: Differentiable Audio-Native DeepDream in Python",
    )
    parser.add_argument(
        "--input-audio",
        "-i",
        type=Path,
        required=True,
        help="Path to input audio file (WAV, MP3, FLAC, OGG, M4A, AAC, etc.)",
    )
    # Legacy/compatibility flag (ignored, as visual mode is removed)
    parser.add_argument(
        "--mode",
        "-m",
        type=str,
        default="native",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="wavegram",
        choices=["wavegram", "cnn14"],
        help="Neural network architecture backbone: 'wavegram' (raw-waveform 1D CNN, preserves acoustic phase & timbre; default) or 'cnn14' (log-mel spectrogram CNN)",
    )
    parser.add_argument(
        "--target-class",
        type=str,
        default=None,
        help="AudioSet class name or integer ID to maximize (e.g. 'Synthesizer', 'Electric guitar', 'Cat', 'Rain')",
    )
    parser.add_argument(
        "--layer",
        type=str,
        default=None,
        help="PANNs convolutional block to maximize (e.g. 'conv_block1' through 'conv_block6')",
    )
    parser.add_argument(
        "--layer-schedule",
        "--layers",
        type=str,
        default=None,
        help="Comma-separated sequence of layers/targets to progress through during dreaming (e.g. 'pre_block1,conv_block3,conv_block5' or 'pre_block1,conv_block3,class'). Total steps are split evenly across stages.",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=None,
        help="Specific feature map / channel index to maximize within the target layer (e.g. 0-255 for conv_block3). If omitted, maximizes mean layer energy across all channels.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Varispeed decimal factor for time-scale dreaming (default: 1.0). Values > 1.0 (e.g. 2.0, 4.0) speed up audio before dreaming then slow back down (yielding macroscopic, ambient/drone textures). Values < 1.0 (e.g. 0.5, 0.25) or negative numbers (e.g. -2, -3 interpreted as 2x or 3x slower, i.e. 1/2, 1/3) slow down audio before dreaming then speed back up (yielding microscopic, dense glitch/transient textures).",
    )
    parser.add_argument(
        "--freq-scale",
        choices=["linear", "log", "harmonic"],
        default="linear",
        help="Frequency scale prior for shaping sonic character: 'linear' (default wideband), 'log' (pink-noise spectral tilt, warm analog low/mid resonance), 'harmonic' (locks hallucination strictly to musical overtones of f0, eliminating metallic clang)",
    )
    parser.add_argument(
        "--f0",
        type=str,
        default="A2",
        help="Fundamental frequency for harmonic scale, either in Hz (e.g. 110.0, 130.81) or note name (e.g. 'A2', 'C3', 'D4'). Default: 'A2' (110 Hz)",
    )
    parser.add_argument(
        "--freq-cutoff",
        type=float,
        default=None,
        help="High-frequency cutoff in Hz (default: 4500 for log, 5000 for harmonic, 8000 for linear). Suppresses harsh ultrasonic noise.",
    )
    parser.add_argument(
        "--phase-mode",
        choices=["original", "hybrid", "griffin-lim"],
        default="original",
        help="Phase reconstruction algorithm: 'original' (default, use raw phase), 'hybrid' (Griffin-Lim phase refinement using dreamed phase as warm start), or 'griffin-lim' (full phase reconstruction from magnitude)",
    )
    parser.add_argument(
        "--phase-weight",
        type=float,
        default=0.5,
        help="Weight for instantaneous frequency / phase continuity regularizer during optimization to prevent inter-frame phase flutter and bubbly vocoder artifacts (default: 0.5, set to 0.0 to disable)",
    )
    parser.add_argument(
        "--steps",
        "-s",
        type=int,
        default=30,
        help="Number of optimization iterations (default: 30)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.005,
        help="Optimizer learning rate (default: 0.005)",
    )
    parser.add_argument(
        "--dream-weight",
        type=float,
        default=1.0,
        help="Dream objective loss multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--content-weight",
        type=float,
        default=0.05,
        help="Content preservation weight to balance original audio fidelity vs dream transformation (default: 0.05)",
    )
    parser.add_argument(
        "--smooth-weight",
        type=float,
        default=2.0,
        help="Acoustic smoothness regularization weight (default: 2.0)",
    )
    parser.add_argument(
        "--orig-mix",
        type=float,
        default=1.0,
        help="Blend factor for carrier audio (1.0 = standard dream, 0.0 = completely eliminate original audio / noise, keeping only the isolated hallucination)",
    )
    parser.add_argument(
        "--init-noise",
        action="store_true",
        help="Initialize optimization from random noise instead of the input audio (creates pure acoustic hallucinations from scratch)",
    )
    parser.add_argument(
        "--out-dir",
        "-o",
        type=Path,
        default=Path("results/audio_dream"),
        help="Output directory to save dreamed audio WAV, summary JSON, and spectrogram PNG",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cuda', 'cpu', or None for auto-detection)",
    )
    return parser.parse_args(args)


def main(argv=None):
    args = parse_args(argv)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Initializing AudioDream Engine on {device}...")
    engine = AudioDreamEngine(device=device)

    # Determine target objective
    target_layer = args.layer
    if args.channel is not None and target_layer is None and args.layer_schedule is None:
        target_layer = "conv_block3"
    target_cls = args.target_class
    if target_layer is None and target_cls is None and args.layer_schedule is None:
        target_cls = "Synthesizer"

    wav_path = engine.dream(
        input_audio_path=args.input_audio,
        output_dir=args.out_dir,
        model_type=args.model,
        speed=args.speed,
        target_class=target_cls,
        layer=target_layer,
        layer_schedule=args.layer_schedule,
        channel=args.channel,
        freq_scale=args.freq_scale,
        f0=args.f0,
        freq_cutoff=args.freq_cutoff,
        phase_mode=args.phase_mode,
        phase_weight=args.phase_weight,
        dream_weight=args.dream_weight,
        content_weight=args.content_weight,
        smooth_weight=args.smooth_weight,
        orig_mix=args.orig_mix,
        init_noise=args.init_noise,
        num_steps=args.steps,
        lr=args.lr,
    )

    print("\nAudio DeepDream completed successfully!")
    print(f"Dreamed Audio: {wav_path}")
    print(f"Spectrogram Plot: {args.out_dir / 'spectrogram_comparison.png'}")


if __name__ == "__main__":
    main()
