"""
Unit tests for AudioDelirium: STFT spectrogram inversion, PANNs model, and engine.
"""

from pathlib import Path
import json
import numpy as np
import pytest
import soundfile as sf
import torch

from audiodelirium.engine import (
    AudioDeliriumEngine,
    build_spectral_mask,
    load_audio,
    parse_f0,
    phase_continuity_loss,
)
from audiodelirium.panns import PANNsCNN14, WavegramCNN14
from audiodelirium.spectrogram import (
    audio_to_stft,
    griffin_lim_refine,
    stft_to_audio,
)


@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def dummy_wav(tmp_path):
    """Creates a 1.0 second 44.1 kHz synthetic stereo sine wave."""
    sr = 44100
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = 0.5 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([sig, sig], axis=1).astype(np.float32)
    path = tmp_path / "test_tone.wav"
    sf.write(str(path), stereo, sr)
    return path


def test_stft_istft_reconstruction(device):
    sr = 44100
    t = torch.linspace(0, 1.0, sr, device=device)
    wave = (0.5 * torch.sin(2 * np.pi * 330 * t)).unsqueeze(0).unsqueeze(0)  # (1, 1, T)

    mag, phase = audio_to_stft(wave, n_fft=1024, hop_length=256)
    recon = stft_to_audio(mag, phase, n_fft=1024, hop_length=256, length=sr)

    diff = torch.abs(wave - recon).max().item()
    assert diff < 1e-4


def test_griffin_lim_refine(device):
    sr = 44100
    wave = torch.randn(1, 1, sr // 4, device=device)
    mag, phase_orig = audio_to_stft(wave, n_fft=1024, hop_length=256)

    phase_gl = griffin_lim_refine(mag, n_fft=1024, hop_length=256, num_iters=4, init_phase=phase_orig)
    assert phase_gl.shape == phase_orig.shape


def test_panns_architecture(device):
    model = PANNsCNN14(
        sample_rate=32000,
        load_pretrained=False,
        device=device,
    )

    wave = torch.randn(1, 32000, device=device)
    out = model(wave, target_layer="conv_block4")

    assert "clipwise_output" in out
    assert out["clipwise_output"].shape == (1, 527)
    assert out["clipwise_output"].min().item() >= 0.0
    assert out["clipwise_output"].max().item() <= 1.0

    assert "logits" in out
    assert out["logits"].shape == (1, 527)

    assert "embedding" in out
    assert out["embedding"].shape == (1, 2048)

    assert "target_activation" in out
    assert out["target_activation"].shape[1] == 512

    assert "stft_real" in out
    assert "stft_imag" in out

    assert model.get_class_index(0) == 0
    assert model.get_class_index("158") == 158
    with pytest.raises(ValueError):
        model.get_class_index("999")
    if "Guitar" in model.labels.values():
        idx = model.get_class_index("Guitar")
        assert isinstance(idx, int)


def test_audio_dream_engine_mini_run(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_native"

    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        target_class=None,
        layer="conv_block2",
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()


def test_audio_dream_engine_target_class_mini_run(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_native_class"

    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        target_class=0,
        layer=None,
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()


def test_audio_dream_engine_channel_mini_run(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_native_channel"

    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        target_class=None,
        layer="conv_block2",
        channel=5,
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "dream_residual.wav").exists()


def test_audio_dream_engine_init_noise_residual(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_native_noise"

    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        target_class=None,
        layer="conv_block2",
        channel=2,
        init_noise=True,
        orig_mix=0.0,
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "dream_residual.wav").exists()
    assert (out_dir / "dream_residual.wav").stat().st_size > 0


def test_parse_f0():
    assert abs(parse_f0("A2") - 110.0) < 1e-3
    assert abs(parse_f0("A4") - 440.0) < 1e-3
    assert abs(parse_f0("C3") - 130.813) < 1e-2
    assert abs(parse_f0(220.0) - 220.0) < 1e-3
    with pytest.raises(ValueError):
        parse_f0("invalid_note")
    with pytest.raises(ValueError):
        parse_f0(0.0)
    with pytest.raises(ValueError):
        parse_f0("-110")


def test_build_spectral_mask():
    device = torch.device("cpu")
    samples = 32000
    sr = 32000

    mask_linear, meta_lin = build_spectral_mask(samples, sr, freq_scale="linear", device=device)
    assert mask_linear.shape == (samples // 2 + 1,)
    assert mask_linear.max().item() > 0.99
    assert meta_lin["freq_scale"] == "linear"

    mask_log, meta_log = build_spectral_mask(samples, sr, freq_scale="log", freq_cutoff=4000.0, device=device)
    assert mask_log.shape == (samples // 2 + 1,)
    assert mask_log.max().item() > 0.99
    assert meta_log["freq_cutoff"] == 4000.0

    mask_harm, meta_harm = build_spectral_mask(samples, sr, freq_scale="harmonic", f0="C3", device=device)
    assert mask_harm.shape == (samples // 2 + 1,)
    assert mask_harm.max().item() > 0.99
    assert abs(meta_harm["f0"] - 130.813) < 1e-2

    with pytest.raises(ValueError):
        build_spectral_mask(samples, sr, freq_scale="harmonic", f0=440.0, freq_cutoff=200.0, device=device)
    with pytest.raises(ValueError):
        build_spectral_mask(samples, sr, freq_scale="linear", freq_cutoff=-10.0, device=device)


def test_audio_dream_engine_freq_scales(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    for scale in ["log", "harmonic"]:
        out_dir = tmp_path / f"audio_dream_{scale}"
        res_wav = engine.dream(
            input_audio_path=dummy_wav,
            output_dir=out_dir,
            target_class=None,
            layer="conv_block2",
            channel=1,
            freq_scale=scale,
            f0="A2",
            num_steps=2,
            load_pretrained=False,
        )

        assert res_wav.exists()
        assert res_wav.stat().st_size > 0
        assert (out_dir / "spectrogram_comparison.png").exists()
        assert (out_dir / "summary.json").exists()
        assert (out_dir / "dream_residual.wav").exists()


def test_audio_dream_engine_phase_modes(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    for p_mode in ["hybrid", "griffin-lim"]:
        out_dir = tmp_path / f"audio_dream_phase_{p_mode}"
        res_wav = engine.dream(
            input_audio_path=dummy_wav,
            output_dir=out_dir,
            target_class=None,
            layer="conv_block2",
            channel=1,
            phase_mode=p_mode,
            phase_weight=1.0,
            num_steps=2,
            load_pretrained=False,
        )

        assert res_wav.exists()
        assert res_wav.stat().st_size > 0
        assert (out_dir / "spectrogram_comparison.png").exists()
        assert (out_dir / "summary.json").exists()
        assert (out_dir / "dream_residual.wav").exists()


def test_wavegram_architecture(device):
    model = WavegramCNN14(
        sample_rate=32000,
        load_pretrained=False,
        device=device,
    )

    wave = torch.randn(1, 32000, device=device)
    # Test 1D raw waveform front-end layer
    out_1d = model(wave, target_layer="pre_block2")
    assert "clipwise_output" in out_1d
    assert out_1d["clipwise_output"].shape == (1, 527)
    assert "target_activation" in out_1d
    assert out_1d["target_activation"].shape[1] == 128  # 128 channels

    # Test 2D convolutional backbone layer
    out_2d = model(wave, target_layer="conv_block3")
    assert "target_activation" in out_2d
    assert out_2d["target_activation"].shape[1] == 256  # 256 channels


def test_wavegram_dream_engine_mini_run(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_wavegram_class"

    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        model_type="wavegram",
        target_class=0,
        layer=None,
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "dream_residual.wav").exists()


def test_wavegram_dream_layer_channel_mini_run(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_wavegram_channel"

    # Test dreaming into 1D front-end layer channel
    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        model_type="wavegram",
        layer="pre_block1",
        channel=4,
        num_steps=2,
        load_pretrained=False,
    )

    assert res_wav.exists()
    assert res_wav.stat().st_size > 0
    assert (out_dir / "spectrogram_comparison.png").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "dream_residual.wav").exists()


def test_audio_dream_engine_speed_varispeed(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    # Read original audio to check length
    orig_data, orig_sr = sf.read(str(dummy_wav))
    orig_len = len(orig_data)

    for spd in [2.0, 0.5]:
        out_dir = tmp_path / f"audio_dream_speed_{spd}"
        res_wav = engine.dream(
            input_audio_path=dummy_wav,
            output_dir=out_dir,
            target_class=None,
            layer="conv_block2",
            channel=0,
            speed=spd,
            num_steps=2,
            load_pretrained=False,
        )

        assert res_wav.exists()
        dreamed_data, dreamed_sr = sf.read(str(res_wav))
        assert dreamed_sr == orig_sr
        assert len(dreamed_data) == orig_len
        assert (out_dir / "summary.json").exists()
        assert (out_dir / "dream_residual.wav").exists()
        res_data, _ = sf.read(str(out_dir / "dream_residual.wav"))
        assert len(res_data) == orig_len

    with pytest.raises(ValueError):
        engine.dream(
            input_audio_path=dummy_wav,
            output_dir=tmp_path / "audio_dream_invalid_speed",
            speed=0.0,
        )


def test_audio_dream_engine_layer_schedule(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    # 1. Comma-separated schedule on CNN14
    out_dir1 = tmp_path / "audio_dream_sched_cnn14"
    res1 = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir1,
        model_type="cnn14",
        layer_schedule="conv_block1,conv_block2",
        num_steps=4,
        load_pretrained=False,
    )
    assert res1.exists()
    with open(out_dir1 / "summary.json") as f:
        summary1 = json.load(f)
    assert summary1["layer_schedule"] == ["conv_block1", "conv_block2"]
    assert len(summary1["target_schedule"]) == 2

    # 2. List schedule mixing 1D frontend, 2D backbone, and class target on Wavegram
    out_dir2 = tmp_path / "audio_dream_sched_wavegram"
    res2 = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir2,
        model_type="wavegram",
        layer_schedule=["pre_block1", "conv_block3", "class"],
        target_class="Synthesizer",
        num_steps=3,
        load_pretrained=False,
    )
    assert res2.exists()
    with open(out_dir2 / "summary.json") as f:
        summary2 = json.load(f)
    assert summary2["layer_schedule"] == ["pre_block1", "conv_block3", "class"]
    assert summary2["target_schedule"] == ["pre_block1", "conv_block3", "class:Synthesizer"]

    # 3. Comma-separated layer parameter behaves as schedule
    out_dir3 = tmp_path / "audio_dream_layer_csv"
    res3 = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir3,
        model_type="cnn14",
        layer="conv_block1,conv_block3",
        num_steps=2,
        load_pretrained=False,
    )
    assert res3.exists()
    with open(out_dir3 / "summary.json") as f:
        summary3 = json.load(f)
    assert summary3["layer_schedule"] == ["conv_block1", "conv_block3"]

    # 4. Invalid layer name in schedule raises ValueError
    with pytest.raises(ValueError, match="Unrecognized target 'non_existent_layer'"):
        engine.dream(
            input_audio_path=dummy_wav,
            output_dir=tmp_path / "audio_dream_invalid_layer",
            model_type="cnn14",
            layer_schedule="conv_block1,non_existent_layer",
            load_pretrained=False,
        )


def test_cli_layer_schedule_args():
    from audiodelirium.cli import parse_args

    args = parse_args(["-i", "dummy.wav", "--layers", "pre_block1,conv_block3,class", "--speed", "1.5"])
    assert args.layer_schedule == "pre_block1,conv_block3,class"
    assert args.speed == 1.5
    assert args.lr is None
    assert not hasattr(args, "mode")


def test_target_precedence_and_channel_validation(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    # Channel without layer defaults consistently to pre_block2 on wavegram
    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=tmp_path / "wg_ch_default",
        model_type="wavegram",
        channel=3,
        num_steps=1,
        load_pretrained=False,
    )
    with open(res_wav.parent / "summary.json") as f:
        s = json.load(f)
    assert s["target_layer"] == "pre_block2"
    assert s["target_channel"] == 3

    # Passing both target_class and layer raises ValueError instead of silently ignoring target_class
    with pytest.raises(ValueError, match="target_class"):
        engine.dream(
            input_audio_path=dummy_wav,
            output_dir=tmp_path / "conflict",
            target_class="Cat",
            layer="conv_block2",
            num_steps=1,
            load_pretrained=False,
        )

    # Out-of-bounds channel raises ValueError even in multi-stage schedules
    with pytest.raises(ValueError, match="out of bounds"):
        engine.dream(
            input_audio_path=dummy_wav,
            output_dir=tmp_path / "oob_sched",
            model_type="cnn14",
            layer_schedule="conv_block1,conv_block3",
            channel=100,
            num_steps=2,
            load_pretrained=False,
        )


def test_griffin_lim_residual_isolation_and_orig_mix_scale(device, tmp_path):
    sr = 32000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    quiet = (0.05 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    in_wav = tmp_path / "quiet.wav"
    sf.write(str(in_wav), quiet, sr)

    engine = AudioDeliriumEngine(device=device)

    # Zero-step-change + Griffin-Lim should yield silence in residual (no phase-mismatch carrier leakage)
    out_gl = engine.dream(
        input_audio_path=in_wav,
        output_dir=tmp_path / "gl_zero_delta",
        model_type="cnn14",
        layer="conv_block2",
        lr=0.0,
        phase_mode="griffin-lim",
        orig_mix=0.0,
        num_steps=1,
        load_pretrained=False,
    )
    out_data, _ = sf.read(str(out_gl))
    res_data, _ = sf.read(str(out_gl.parent / "dream_residual.wav"))
    assert np.allclose(out_data, 0.0, atol=1e-4)
    assert np.allclose(res_data, 0.0, atol=1e-4)

    # orig_mix=0.5 should preserve quiet carrier scale (~0.025) rather than peak-boosting to 0.95
    out_mix = engine.dream(
        input_audio_path=in_wav,
        output_dir=tmp_path / "quiet_mix",
        model_type="cnn14",
        layer="conv_block2",
        lr=0.0,
        orig_mix=0.5,
        num_steps=1,
        load_pretrained=False,
    )
    mix_data, _ = sf.read(str(out_mix))
    assert 0.01 < np.abs(mix_data).max() < 0.05


def test_load_audio(dummy_wav):
    # Test WAV
    data, sr = load_audio(dummy_wav)
    assert sr == 44100
    assert data.ndim == 2

    # Test M4A decoding if test file exists
    m4a_path = Path("input_audio/eq_piano.m4a")
    if m4a_path.exists():
        m4a_data, m4a_sr = load_audio(m4a_path)
        assert m4a_sr > 0
        assert m4a_data.ndim == 2
        assert len(m4a_data) > 0


def test_audio_dream_engine_negative_speed(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)
    out_dir = tmp_path / "audio_dream_neg_speed"

    # --speed -2 should be converted to 0.5x
    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=out_dir,
        speed=-2.0,
        num_steps=2,
        load_pretrained=False,
    )
    assert res_wav.exists()
    with open(out_dir / "summary.json") as f:
        summary = json.load(f)
    assert summary["speed"] == -2.0
    assert abs(summary["speed_factor"] - 0.5) < 1e-4


def test_coprime_varispeed_and_bounds(device, dummy_wav, tmp_path):
    engine = AudioDeliriumEngine(device=device)

    # Decimal speed that previously caused coprime polyphase hang (44100 * 1.33 vs 32000)
    res_wav = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=tmp_path / "coprime_speed",
        layer="conv_block2",
        speed=1.33,
        num_steps=1,
        load_pretrained=False,
    )
    assert res_wav.exists()
    data, sr = sf.read(str(res_wav))
    assert sr == 44100
    assert len(data) == 44100

    with pytest.raises(ValueError, match="Negative speed shorthand"):
        engine.dream(input_audio_path=dummy_wav, output_dir=tmp_path / "bad_neg", speed=-0.5, load_pretrained=False)

    with pytest.raises(ValueError, match="num_steps"):
        engine.dream(
            input_audio_path=dummy_wav,
            output_dir=tmp_path / "bad_steps",
            layer_schedule="conv_block2,conv_block3,conv_block4",
            num_steps=2,
            load_pretrained=False,
        )


def test_phase_continuity_and_wavegram_regularization(device, dummy_wav, tmp_path):
    from audiodelirium.panns import STFT

    stft = STFT(1024, 320).to(device)
    t = torch.arange(32000, device=device, dtype=torch.float32) / 32000.0
    # Off-bin pure tone (A2 = 110 Hz) should have near-zero interior phase error
    sine = torch.sin(2.0 * np.pi * 110.0 * t).view(1, 1, -1).requires_grad_(True)
    r, i = stft(sine)
    err_sine = phase_continuity_loss(r[:, :, 2:-2, :], i[:, :, 2:-2, :])
    assert err_sine.item() < 1e-4
    err_sine.backward()
    assert torch.isfinite(sine.grad).all()

    noise = torch.randn(1, 1, 32000, device=device)
    rn, in_ = stft(noise)
    err_noise = phase_continuity_loss(rn[:, :, 2:-2, :], in_[:, :, 2:-2, :])
    assert err_noise.item() > 0.2

    # Wavegram must actively optimize with phase_weight > 0 (not silently ignore it)
    engine = AudioDeliriumEngine(device=device)
    np.random.seed(7)
    torch.manual_seed(7)
    out_zero = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=tmp_path / "wg_phase0",
        model_type="wavegram",
        layer="pre_block2",
        init_noise=True,
        phase_weight=0.0,
        num_steps=2,
        load_pretrained=False,
    )
    np.random.seed(7)
    torch.manual_seed(7)
    out_reg = engine.dream(
        input_audio_path=dummy_wav,
        output_dir=tmp_path / "wg_phase5",
        model_type="wavegram",
        layer="pre_block2",
        init_noise=True,
        phase_weight=5.0,
        num_steps=2,
        load_pretrained=False,
    )
    d0, _ = sf.read(str(out_zero))
    d5, _ = sf.read(str(out_reg))
    assert np.abs(d0 - d5).max() > 1e-4


def test_evaluate_paper_descriptors_resampling_and_diagonal(tmp_path):
    from scripts.evaluate_paper import compute_audio_descriptors

    # 16 kHz carrier modulated at 25 Hz: only detectable above 20 Hz after resampling to 32 kHz
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    mod_env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 25.0 * t))
    sig = (0.4 * mod_env * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    mod_wav = tmp_path / "mod_16k.wav"
    sf.write(str(mod_wav), sig, sr)

    desc_mod = compute_audio_descriptors(mod_wav, target_sr=32000)
    assert desc_mod["mod_fast_ratio"] > 0.3

    # Pure stationary sine wave should have near-zero temporal non-stationarity
    pure = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pure_wav = tmp_path / "pure_16k.wav"
    sf.write(str(pure_wav), pure, sr)
    desc_pure = compute_audio_descriptors(pure_wav, target_sr=32000)
    assert desc_pure["temporal_nonstationarity"] < 0.01
    assert desc_pure["phase_error"] < 0.02

    # Multi-band transition should yield high temporal non-stationarity
    n_seg = 2048
    t_seg = np.arange(n_seg) / 32000.0
    seg_a = sum(0.05 * np.sin(2.0 * np.pi * f * t_seg) for f in range(500, 4000, 200))
    seg_b = sum(0.05 * np.sin(2.0 * np.pi * f * t_seg) for f in range(8000, 15000, 200))
    step_wav = tmp_path / "step_32k.wav"
    sf.write(str(step_wav), np.concatenate([seg_a, seg_b]).astype(np.float32), 32000)
    desc_step = compute_audio_descriptors(step_wav, target_sr=32000)
    assert desc_step["temporal_nonstationarity"] > 0.4


def test_chunked_gradient_accumulation(device, tmp_path):
    from audiodelirium.cli import parse_args

    args = parse_args(["-i", "dummy.wav", "--chunk-seconds", "10.0"])
    assert args.chunk_seconds == 10.0

    # 5.0s stereo audio with chunk_seconds=2.0 runs across 3 overlapping windows
    sr = 32000
    t = np.linspace(0, 5.0, sr * 5, endpoint=False)
    sig = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    long_wav = tmp_path / "five_sec.wav"
    sf.write(str(long_wav), stereo, sr)

    engine = AudioDeliriumEngine(device=device)
    out = engine.dream(
        input_audio_path=long_wav,
        output_dir=tmp_path / "chunked_out",
        model_type="cnn14",
        layer="conv_block2",
        chunk_seconds=2.0,
        num_steps=2,
        load_pretrained=False,
    )
    assert out.exists()
    data, out_sr = sf.read(str(out))
    assert out_sr == sr
    assert len(data) == sr * 5
    with open(out.parent / "summary.json") as f:
        s = json.load(f)
    assert s["chunk_seconds"] == 2.0

    with pytest.raises(ValueError, match="chunk_seconds"):
        engine.dream(
            input_audio_path=long_wav,
            output_dir=tmp_path / "bad_chunk",
            chunk_seconds=0.5,
            num_steps=1,
            load_pretrained=False,
        )


def test_evaluate_paper_ducking_report_and_figure(tmp_path):
    from scripts.evaluate_paper import (
        build_experiment_jobs,
        compute_ducking_report,
        make_fig_phase_ducking,
    )

    sr = 32000
    dur_s = 2.0
    t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False)
    # Synthetic 60 Hz 808-like kicks at t = 0.4s, 1.0s, 1.6s + steady 5 kHz texture
    kicks = np.zeros_like(t)
    for t0 in (0.4, 1.0, 1.6):
        dt = np.maximum(0.0, t - t0)
        env = (t >= t0) * np.exp(-dt / 0.08)
        kicks += 0.6 * env * np.sin(2.0 * np.pi * 60.0 * dt)
    hf_steady = 0.04 * np.sin(2.0 * np.pi * 5000.0 * t)
    drum_wav = tmp_path / "kick_loop.wav"
    sf.write(str(drum_wav), (kicks + hf_steady).astype(np.float32), sr)

    jobs = build_experiment_jobs(
        suites=["ducking"],
        ref_noise_wav=drum_wav,
        musical_wav=None,
        seeds=[42],
        steps=12,
        schedule_steps=12,
        probe_cutoff=8000.0,
        channel_layer="conv_block3",
        channels=[0],
        drum_wav=drum_wav,
        ducking_steps=10,
    )
    assert len(jobs) == 4
    assert {j["condition"] for j in jobs} == {
        "duck_cnn14_pw0",
        "duck_cnn14_pw5",
        "duck_wavegram_pw0",
        "duck_wavegram_pw5",
    }

    # Build synthetic outputs where pw=5 ducks 5 kHz residual during kicks
    kick_gate = np.ones_like(t)
    for t0 in (0.4, 1.0, 1.6):
        dt = np.maximum(0.0, t - t0)
        kick_gate *= 1.0 - 0.92 * ((t >= t0) * np.exp(-dt / 0.14))

    records = []
    for job in jobs:
        rdir = tmp_path / "runs" / job["condition"]
        rdir.mkdir(parents=True, exist_ok=True)
        is_pw5 = job["phase_weight"] > 0
        res = (hf_steady * (kick_gate if is_pw5 else 1.0)).astype(np.float32)
        mix = (kicks + res).astype(np.float32)
        wav_p = rdir / "dreamed_audio.wav"
        res_p = rdir / "dream_residual.wav"
        sf.write(str(wav_p), mix, sr)
        sf.write(str(res_p), (res / (np.max(np.abs(res)) + 1e-8) * 0.95).astype(np.float32), sr)
        records.append({
            "suite": "ducking",
            "condition": job["condition"],
            "label": job["label"],
            "model_type": job["model_type"],
            "seed": 42,
            "wav_path": str(wav_p),
        })

    report = compute_ducking_report(records, drum_wav, out_dir=tmp_path)
    assert report is not None
    assert report["num_kicks_detected"] == 3
    assert (tmp_path / "ducking_analysis.json").exists()
    assert report["runs"]["duck_cnn14_pw5"]["residual"]["bands"]["high"]["kick_vs_pre_db"] < -6.0
    assert report["runs"]["duck_cnn14_pw0"]["residual"]["bands"]["high"]["kick_vs_pre_db"] > -1.0

    fig_path = make_fig_phase_ducking(records, drum_wav, tmp_path / "fig_phase_ducking.png", report=report)
    assert fig_path is not None and fig_path.exists() and fig_path.stat().st_size > 0



