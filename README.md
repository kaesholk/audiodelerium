# AudioDelerium

**AudioDelerium** is a PyTorch library and CLI for gradient-based activation maximization on audio waveforms using PANNs (*Pretrained Audio Neural Networks*) trained on AudioSet's 527 classes.

It optimizes an audio waveform directly via AdamW to maximize target class logits or intermediate layer L2 activations in either **Wavegram-CNN14** (`wavegram`, raw 1D waveform + 2D CNN) or **CNN14** (`cnn14`, 64-bin log-mel spectrogram + 2D CNN).

---

## Installation

```bash
pip install -e .
```

### Requirements
- Python >= 3.10
- `torch >= 2.0.0`, `torchaudio >= 2.0.0`
- `soundfile >= 0.12.0`, `imageio-ffmpeg >= 0.4.0`
- `numpy >= 1.22.0`, `matplotlib >= 3.7.0`, `tqdm >= 4.65.0`
- `scipy` (optional, used by `scripts/evaluate_paper.py`)

Pretrained PANNs weights (`Wavegram_Cnn14_mAP=0.389.pth`, ~309 MB; `Cnn14_mAP=0.431.pth`, ~312 MB) and AudioSet class labels (`class_labels_indices.csv`) are downloaded and cached automatically in `~/.cache/audiodelerium/panns/`.

---

## CLI Usage

Run via the installed `audiodelerium` command or `python -m audiodelerium`.

### Target Class Maximization
```bash
# Maximize an AudioSet class by name or integer ID using Wavegram-CNN14 (default)
audiodelerium -i input.wav --target-class "Synthesizer" --steps 30 -o results/synth_wavegram
audiodelerium -i input.wav --target-class 158 --model cnn14 --steps 30 -o results/synth_cnn14
```

### Layer & Channel Maximization
Available target layers:
- `wavegram`: `pre_conv0`, `pre_block1`–`pre_block4`, `conv_block2`–`conv_block6`, `fc1`
- `cnn14`: `conv_block1`–`conv_block6`, `fc1`

```bash
# Maximize mean squared activation of a layer or a single channel
audiodelerium -i input.wav --model wavegram --layer pre_block2 --channel 10 -o results/wg_ch10
audiodelerium -i input.wav --model cnn14 --layer conv_block3 --channel 42 -o results/cnn_ch42
```

### Multi-Stage Layer Schedules
Split optimization steps evenly across a comma-separated sequence of layers and/or classes:
```bash
audiodelerium -i input.wav --model wavegram --layers "pre_block1,conv_block3,class" --target-class "Synthesizer" --steps 30 -o results/sched
audiodelerium -i input.wav --model wavegram --layers "pre_block2,class:Electric guitar,class:Synthesizer" --steps 30 -o results/morph
```

### Frequency-Domain Gradient Conditioning
Apply a zero-phase FFT mask to parameter gradients at each step:
- `linear` (default): wideband up to sigmoid rolloff (`--freq-cutoff`, default `8000` Hz)
- `log`: $1 / f^{0.75}$ spectral weighting with sigmoid rolloff (`--freq-cutoff`, default `4500` Hz)
- `harmonic`: Gaussian comb at integer multiples $k \cdot f_0$ (`--f0` in Hz or note name, default `A2`; `--freq-cutoff`, default `5000` Hz)

```bash
audiodelerium -i input.wav --layer conv_block3 --freq-scale log --freq-cutoff 4500
audiodelerium -i input.wav --layer conv_block3 --freq-scale harmonic --f0 C3
```

### Phase Regularization & Reconstruction
```bash
# Second-order inter-frame phase continuity regularizer + Griffin-Lim warm-started post-processing
audiodelerium -i input.wav --layer conv_block3 --phase-weight 1.0 --phase-mode hybrid
```

### Varispeed Time Scaling
Resample input audio by `speed` prior to 32 kHz optimization, then apply inverse resampling back to the original sample rate and duration:
- `speed > 1.0`: compresses duration before optimization and expands afterward (scales dreamed frequencies down by `1 / speed`).
- `0 < speed < 1.0` or `speed <= -1.0` (interpreted as `1 / |speed|`): expands duration before optimization and compresses afterward (scales dreamed frequencies up by `1 / speed_factor`).

```bash
audiodelerium -i input.wav --target-class "Synthesizer" --speed 2.0 -o results/speed_2x
audiodelerium -i input.wav --target-class "Synthesizer" --speed -2 -o results/speed_half
```

### Noise Initialization, Residual Mixing & Long-File Chunking
```bash
# Optimize starting from Gaussian noise and output only the optimization delta
audiodelerium -i input.wav --layer conv_block3 --init-noise --orig-mix 0.0 -o results/from_noise

# Adjust gradient-accumulation window size (in seconds at 32 kHz) for long inputs
audiodelerium -i long_input.m4a --chunk-seconds 15.0 -o results/long_run
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-i`, `--input-audio` | *(required)* | Input audio file path (WAV, FLAC, OGG, MP3, M4A, AAC, etc.) |
| `--model` | `wavegram` | Backbone model: `wavegram` or `cnn14` |
| `--target-class` | `None` | AudioSet class name or integer index `0–526` (defaults to `"Synthesizer"` if no layer/schedule/channel is given) |
| `--layer` | `None` | Single target layer (or comma-separated schedule) |
| `--layers`, `--layer-schedule` | `None` | Comma-separated sequence of layers or `class[:target]` stages |
| `--channel` | `None` | Channel index within target layer (`None` maximizes all channels) |
| `--speed` | `1.0` | Varispeed scale factor (`<= -1.0` mapped to `1 / \|speed\|`) |
| `--freq-scale` | `linear` | Gradient FFT mask mode: `linear`, `log`, or `harmonic` |
| `--f0` | `A2` | Fundamental frequency in Hz or note name for `--freq-scale harmonic` |
| `--freq-cutoff` | `None` | Cutoff in Hz (`8000` linear, `4500` log, `5000` harmonic) |
| `--phase-mode` | `original` | Post-optimization phase mode: `original`, `hybrid`, or `griffin-lim` |
| `--phase-weight` | `0.5` | Second-order inter-frame phase continuity penalty weight |
| `-s`, `--steps` | `30` | Number of optimization iterations |
| `--lr` | `None` | AdamW learning rate (`0.001` for `wavegram`, `0.005` for `cnn14`) |
| `--dream-weight` | `1.0` | Multiplier on target class/layer objective |
| `--content-weight` | `0.05` | L2 content preservation weight against initial seed |
| `--smooth-weight` | `2.0` | L1 adjacent-sample difference penalty weight |
| `--orig-mix` | `1.0` | Carrier blend factor (`0.0` outputs only the optimization residual) |
| `--init-noise` | `False` | Initialize optimization from Gaussian noise (`std=0.05`) instead of input audio |
| `--chunk-seconds` | `20.0` | Max window size in seconds at 32 kHz per forward/backward pass (`0` disables) |
| `-o`, `--out-dir` | `results/audio_dream` | Output directory |
| `--device` | `None` | PyTorch device string (`cuda`, `cpu`, or auto-detect if omitted) |

### Output Files
Each run writes four files to `--out-dir`:
- `dreamed_audio.wav`: final output waveform (16-bit PCM at the input sample rate)
- `dream_residual.wav`: peak-normalized difference between optimized and initial waveforms
- `spectrogram_comparison.png`: waveform and spectrogram comparison plot
- `summary.json`: run configuration and output paths

---

## Python API

```python
import torch
from audiodelerium import AudioDeleriumEngine

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
engine = AudioDeleriumEngine(device=device)

wav_path = engine.dream(
    input_audio_path="input.wav",
    output_dir="results/dream",
    model_type="wavegram",
    layer_schedule=["pre_block1", "conv_block3", "class"],
    target_class="Synthesizer",
    speed=1.5,
    freq_scale="harmonic",
    f0="C3",
    num_steps=30,
)
```

---

## Tests & Evaluation

```bash
# Run unit tests
pytest -v

# Run controlled evaluation experiments and generate figures
python scripts/evaluate_paper.py --out-dir results/paper_eval
```

---

## License

MIT License
