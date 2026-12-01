"""
Batch-process segmented AudioSet ontology clips with AudioDelirium (CNN14) and
reassemble them in exact chronological order into a single processed WAV track.

For each non-deleted segment in `ontology_segments.csv`:
- Uses `--target-class <ontology_name>` for all 527 exact PANNs AudioSet classes.
- Falls back to `--layers conv_block6,conv_block5,conv_block4,conv_block3,conv_block2,conv_block1`
  for the 104 AudioSet ontology nodes not present in PANNs CNN14's 527-class head.
- Preserves exact original sample counts and 48 kHz stereo PCM_16 layout so the
  reassembled track matches `ontology_audio.wav` frame-for-frame.
"""

import argparse
import csv
import os
import shlex
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

import audiodream.engine as ad_engine
from audiodelirium.engine import AudioDeliriumEngine
from audiodelirium.panns import load_model


DEFAULT_FALLBACK_LAYERS = "conv_block6,conv_block5,conv_block4,conv_block3,conv_block2,conv_block1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-process AudioSet ontology segments with AudioDelirium and reassemble."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("input_audio/ontology/ontology_segments.csv"),
        help="Path to segmentation review CSV.",
    )
    parser.add_argument(
        "--segments-dir",
        type=Path,
        default=Path("input_audio/ontology/segments"),
        help="Directory containing segmented input WAV clips.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/ontology/processed_segments"),
        help="Root output directory for per-segment AudioDelirium outputs.",
    )
    parser.add_argument(
        "--reassembled-out",
        type=Path,
        default=Path("results/ontology/processed_audio.wav"),
        help="Output path for the reassembled processed WAV track.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("results/ontology/processed_manifest.csv"),
        help="Output CSV recording per-clip processing mode, command, and verification stats.",
    )
    parser.add_argument("--steps", type=int, default=30, help="Optimization steps per clip.")
    parser.add_argument("--freq-scale", type=str, default="log", help="Frequency scale prior.")
    parser.add_argument("--speed", type=float, default=-2.0, help="Varispeed factor.")
    parser.add_argument(
        "--fallback-layers",
        type=str,
        default=DEFAULT_FALLBACK_LAYERS,
        help="Layer schedule used when ontology_name is not in PANNs 527 classes.",
    )
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda' or 'cpu').")
    parser.add_argument("--no-resume", action="store_true", help="Re-process even if output exists.")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N clips (for testing).")
    parser.add_argument(
        "--reassemble-only",
        action="store_true",
        help="Skip dreaming and only reassemble existing processed segments.",
    )
    parser.add_argument(
        "--audio-filename",
        type=str,
        default="dreamed_audio.wav",
        help="Per-segment WAV filename to reassemble (e.g. 'dreamed_audio.wav' or 'dream_residual.wav').",
    )
    return parser.parse_args()


def load_segment_rows(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] != "deleted"]
    rows.sort(key=lambda r: int(r["clip_index"]))
    return rows


def build_equivalent_cli(
    clip_rel_path: Path,
    clip_out_dir: Path,
    target_class: Optional[str],
    fallback_layers: str,
    steps: int,
    freq_scale: str,
    speed: float,
) -> str:
    speed_arg = str(int(speed)) if float(speed).is_integer() else str(speed)
    parts = [
        "audiodelirium",
        "-i", str(clip_rel_path),
        "--model", "cnn14",
    ]
    if target_class is not None:
        parts.extend(["--target-class", target_class])
    else:
        parts.extend(["--layers", fallback_layers])
    parts.extend([
        "--steps", str(steps),
        "--freq-scale", freq_scale,
        "--speed", speed_arg,
        "-o", str(clip_out_dir),
    ])
    return " ".join(shlex.quote(p) for p in parts)


def reassemble_segments(
    rows: List[Dict[str, str]],
    segments_dir: Path,
    out_dir: Path,
    reassembled_out: Path,
    audio_filename: str = "dreamed_audio.wav",
) -> int:
    pieces: List[np.ndarray] = []
    expected_sr: Optional[int] = None
    expected_channels: Optional[int] = None
    total_orig_frames = 0

    for row in rows:
        in_wav = segments_dir / row["filename"]
        orig_info = sf.info(str(in_wav))
        total_orig_frames += orig_info.frames

        proc_wav = out_dir / Path(row["filename"]).stem / audio_filename
        if not proc_wav.exists():
            raise FileNotFoundError(f"Missing processed segment: {proc_wav}")

        data, sr = sf.read(str(proc_wav), dtype="int16")
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        if expected_sr is None:
            expected_sr = sr
            expected_channels = data.shape[1]
        assert sr == expected_sr == orig_info.samplerate, (
            f"Sample rate mismatch on {proc_wav}: {sr} vs {orig_info.samplerate}"
        )
        assert data.shape[1] == expected_channels == orig_info.channels, (
            f"Channel mismatch on {proc_wav}: {data.shape[1]} vs {orig_info.channels}"
        )
        assert data.shape[0] == orig_info.frames, (
            f"Frame count mismatch on {proc_wav}: {data.shape[0]} vs {orig_info.frames}"
        )
        pieces.append(data)

    reassembled = np.concatenate(pieces, axis=0)
    assert reassembled.shape[0] == total_orig_frames
    reassembled_out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(reassembled_out), reassembled, expected_sr, subtype="PCM_16")
    print(
        f"\nReassembled {len(pieces)} processed segments -> {reassembled_out} "
        f"({reassembled.shape[0]} samples, {reassembled.shape[0] / expected_sr:.6f}s @ {expected_sr} Hz)"
    )
    return reassembled.shape[0]


def main() -> None:
    args = parse_args()
    rows = load_segment_rows(args.csv)
    if args.limit is not None:
        rows = rows[: args.limit]

    device = (
        torch.device(args.device)
        if args.device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load PANNs CNN14 once and reuse across all segments via monkeypatched load_model
    cached_panns = load_model("cnn14", sample_rate=32000, load_pretrained=True, device=device)
    exact_panns_classes = {name.lower(): name for name in cached_panns.labels.values()}

    orig_load_model = ad_engine.load_model

    def cached_load_model(
        model_name: str = "wavegram",
        sample_rate: int = 32000,
        classes_num: int = 527,
        load_pretrained: bool = True,
        device: torch.device = torch.device("cpu"),
    ):
        if (
            model_name.lower() in ("cnn14", "panns", "pannscnn14")
            and sample_rate == 32000
            and classes_num == 527
            and load_pretrained
            and device == cached_panns.device
        ):
            return cached_panns
        return orig_load_model(
            model_name=model_name,
            sample_rate=sample_rate,
            classes_num=classes_num,
            load_pretrained=load_pretrained,
            device=device,
        )

    ad_engine.load_model = cached_load_model
    engine = AudioDeliriumEngine(device=device)

    manifest_rows: List[Dict[str, str]] = []
    t_batch_start = time.time()
    n_target_class = 0
    n_fallback = 0
    n_skipped_resume = 0

    try:
        for i, row in enumerate(rows):
            fname = row["filename"]
            ont_name = row["ontology_name"]
            in_wav = args.segments_dir / fname
            clip_out_dir = args.out_dir / Path(fname).stem
            dreamed_wav = clip_out_dir / "dreamed_audio.wav"
            summary_json = clip_out_dir / "summary.json"

            matched_name = exact_panns_classes.get(ont_name.lower())
            if matched_name is not None:
                mode = "target_class"
                n_target_class += 1
            else:
                mode = "layer_schedule_fallback"
                n_fallback += 1

            cli_cmd = build_equivalent_cli(
                clip_rel_path=in_wav,
                clip_out_dir=clip_out_dir,
                target_class=matched_name,
                fallback_layers=args.fallback_layers,
                steps=args.steps,
                freq_scale=args.freq_scale,
                speed=args.speed,
            )

            orig_info = sf.info(str(in_wav))
            t_clip_start = time.time()
            resumed = False

            if not args.reassemble_only:
                if not args.no_resume and dreamed_wav.exists() and summary_json.exists():
                    try:
                        proc_info = sf.info(str(dreamed_wav))
                        if proc_info.frames == orig_info.frames and proc_info.samplerate == orig_info.samplerate:
                            resumed = True
                            n_skipped_resume += 1
                    except Exception:
                        resumed = False

                if not resumed:
                    engine.dream(
                        input_audio_path=in_wav,
                        output_dir=clip_out_dir,
                        model_type="cnn14",
                        target_class=matched_name,
                        layer_schedule=None if matched_name is not None else args.fallback_layers,
                        num_steps=args.steps,
                        freq_scale=args.freq_scale,
                        speed=args.speed,
                    )
                    plt.close("all")

            elapsed = time.time() - t_clip_start
            proc_info = sf.info(str(dreamed_wav))
            assert proc_info.frames == orig_info.frames, (
                f"Length mismatch for {fname}: {proc_info.frames} vs {orig_info.frames}"
            )

            if (i + 1) % 25 == 0 or i < 5 or (i + 1) == len(rows):
                total_elapsed = time.time() - t_batch_start
                print(
                    f"[{i + 1}/{len(rows)}] {fname} | mode={mode} | "
                    f"{'RESUMED' if resumed else f'{elapsed:.2f}s'} | total={total_elapsed:.1f}s",
                    flush=True,
                )

            manifest_rows.append({
                "ontology_index": row["ontology_index"],
                "clip_index": row["clip_index"],
                "ontology_name": ont_name,
                "filename": fname,
                "mode": mode,
                "panns_target_class": matched_name or "",
                "fallback_layers": "" if matched_name else args.fallback_layers,
                "orig_frames": str(orig_info.frames),
                "processed_frames": str(proc_info.frames),
                "duration_s": f"{orig_info.frames / orig_info.samplerate:.6f}",
                "processed_wav": str(dreamed_wav),
                "cli_equivalent": cli_cmd,
            })
    finally:
        ad_engine.load_model = orig_load_model

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(
        f"\nBatch summary: {len(rows)} clips ({n_target_class} target_class, "
        f"{n_fallback} layer_schedule_fallback, {n_skipped_resume} resumed)"
    )

    reassemble_segments(rows, args.segments_dir, args.out_dir, args.reassembled_out, audio_filename=args.audio_filename)


if __name__ == "__main__":
    main()
