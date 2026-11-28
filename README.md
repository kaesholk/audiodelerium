# AudioDelerium

**AudioDelerium** is an activation maximization library for differentiable audio neural networks in PyTorch. It directly sculpts, mutates, and synthesizes audio waveforms in acoustic feature space using PANNs (*Pretrained Audio Neural Networks*), trained on Google AudioSet's 527 sound classes.

- **Dual Neural Backbones (`--model`)**:
  - `wavegram` (Default): **Wavegram-CNN14** operates directly on raw 1D time-domain waveforms using learned convolutional filterbanks, preserving acoustic phase coherence and musical body (cuts high-frequency sizzle by half).
  - `cnn14`: **CNN14** processes 64-bin log-mel spectrograms for classic spectral feature maximization.
- **Class Maximization**: Morphs audio waveforms toward specific target categories (e.g. *Synthesizer*, *Electric guitar*, *Thunderstorm*, *Cat*).
- **Acoustic Layer & Channel Maximization**: Taps 1D raw waveform blocks (`pre_conv0`, `pre_block1` through `pre_block3`), 2D wavegram blocks (`pre_block4`, `conv_block2` through `conv_block6`), or isolates individual feature channels.
- **Spectral Frequency Conditioning**: Shape sonic character via `linear`, `log` (warm pink-noise tilt), or `harmonic` (locks hallucinations to musical overtone series of a base pitch $f_0$).
- **Phase Coherence & Anti-Flutter**: Differentiable instantaneous frequency regularizer (`--phase-weight`) and hybrid Griffin-Lim phase projection (`--phase-mode hybrid`) to eliminate watery vocoder flutter.
- **Multi-Scale Varispeed Time Pyramids (`--speed`)**: Alter the temporal scale during dreaming (values > 1.0 like 2.0 speed up audio before dreaming to synthesize expansive macro-phrase ambient drones; values < 1.0 like 0.5 slow down audio to hallucinate microscopic, dense granular glitch transients), then losslessly restores the original playback speed.
- **Pure Synthesis from Noise**: Initialize from random noise (`--init-noise`) and subtract the carrier (`--orig-mix 0.0`) to hallucinate brand-new acoustic textures from scratch.

---

## Installation

```bash
git clone https://github.com/your-username/audiodelerium.git
cd audiodelerium
pip install -e .
```

### Requirements
- Python >= 3.10
- PyTorch >= 2.0.0
- torchaudio >= 2.0.0
- soundfile >= 0.12.0
- matplotlib >= 3.7.0
- numpy, tqdm

---

## Quickstart CLI

### 1. Target Sound Categories (Wavegram vs CNN14)
```bash
# Morph audio toward AudioSet category 'Synthesizer' using Wavegram-CNN14 (raw waveform)
audiodelerium -i input.wav --model wavegram --target-class "Synthesizer" --steps 30 -o results/synth_wavegram

# Standard log-mel spectrogram CNN14
audiodelerium -i input.wav --model cnn14 --target-class "Synthesizer" --steps 30 -o results/synth_cnn14
```

### 2. Feature Maps & Acoustic Layers
```bash
# Maximize 1D raw waveform features in pre_block2
audiodelerium -i input.wav --model wavegram --layer pre_block2 --channel 10 --steps 30 -o results/wavegram_chan10

# Maximize 2D feature maps in conv_block3
audiodelerium -i input.wav --model wavegram --layer conv_block3 --channel 42 --steps 30 -o results/wavegram_chan42
```

### 3. Sonic Character & Frequency Scales
```bash
# Warm analog tilt (tames high sizzle, emphasizes musical formants)
audiodelerium -i input.wav --model wavegram --layer conv_block3 --channel 42 --freq-scale log --freq-cutoff 4500

# Musical harmonic series (locks hallucination to overtones of pitch C3 / 130.8 Hz)
audiodelerium -i input.wav --model wavegram --layer conv_block3 --channel 42 --freq-scale harmonic --f0 C3
```

### 4. Phase Coherence & Anti-Bubbling
```bash
# Enforce smooth phase progression and apply hybrid Griffin-Lim refinement
audiodelerium -i input.wav --layer conv_block3 --channel 42 --phase-weight 1.0 --phase-mode hybrid
```

### 5. Pure Acoustic Hallucinations from Noise
```bash
# Synthesize audio from scratch, subtracting the initial noise floor
audiodelerium -i input.wav --model wavegram --layer conv_block3 --channel 42 --init-noise --orig-mix 0.0 --freq-scale harmonic --f0 A2
```

### 6. Multi-Scale Time Pyramids (Varispeed)
```bash
# Speed up 2x (speed 2.0) before dreaming, then slow back down:
# Hallucinates expansive, slow-moving ambient clouds & drones
audiodelerium -i input.wav --model wavegram --target-class "Synthesizer" --speed 2.0 -o results/speed_up_macro

# Slow down 2x (speed 0.5 or -2) before dreaming, then speed back up:
# Hallucinates dense, hyper-detailed micro-glitches & rapid transients
audiodelerium -i input.wav --model wavegram --target-class "Synthesizer" --speed 0.5 -o results/slow_down_micro

# Slow down 3x using negative shorthand (--speed -3 -> 0.333x):
audiodelerium -i input.m4a --model cnn14 --layer conv_block3 --channel 5 --speed -3 -o results/slow_down_3x
```

### 7. Layer Scheduling (Multi-Stage Representation Traversal)
Progress across representations partway through optimization (e.g. from 1D acoustic frontends to mid-level spectral filters up to semantic classes):
```bash
# Bottom-Up Schedule: 1D waveform frontend -> 2D spectrogram blocks -> semantic AudioSet class
audiodelerium -i input.wav --model wavegram --layers pre_block1,conv_block3,class --target-class "Synthesizer" --steps 30 -o results/sched_bottom_up

# Coarse-to-Fine Spectral Progression: low-level conv to high-level conv
audiodelerium -i input.wav --model cnn14 --layers conv_block1,conv_block3,conv_block5 --steps 45 -o results/sched_coarse_fine

# Dynamic Multi-Class Morphing: transition between different musical sources
audiodelerium -i input.wav --model wavegram --layers "pre_block2,class:Electric guitar,class:Synthesizer" --steps 30 -o results/morph
```

---

## Python API

```python
import torch
from audiodelerium import AudioDeleriumEngine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
engine = AudioDeleriumEngine(device=device)

# Dream with multi-stage layer schedule across raw waveform frontend and semantic class
wav_path = engine.dream(
    input_audio_path="input.wav",
    output_dir="results/dream",
    model_type="wavegram",  # "wavegram" or "cnn14"
    layer_schedule=["pre_block1", "conv_block3", "class"],
    target_class="Synthesizer",
    speed=1.5,
    freq_scale="harmonic",
    f0="C3",
    num_steps=30,
    lr=0.001,
)
```

---

## Architectural Highlights

- **Wavegram-CNN14 Direct Waveform Inversion**: Eliminates STFT phase discarding by running 1D time-domain convolutions and learned filterbanks directly over the audio signal.
- **Pure PyTorch Implementation**: Exact differentiable STFT, LogmelFilterBank, and Wavegram frontend matching official PANNs checkpoint weights.
- **Spectral Masking**: Zero-phase frequency-domain gradient conditioning (`linear`, `log`, `harmonic`).
- **Phase Continuity Regularization**: Differentiable inter-frame phase advancement penalty preventing bubbly vocoder artifacts.
- **Automated Checkpoint Caching**: PANNs CNN14 (~312 MB) and Wavegram-CNN14 (~309 MB) weights from Zenodo and AudioSet labels are cached automatically in `~/.cache/audiodelerium/panns/`.

---

## License

MIT License
