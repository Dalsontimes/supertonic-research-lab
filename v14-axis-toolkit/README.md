# V14 Axis Toolkit
[한국어](README.ko.md) · [Research laboratory](../README.md)

A standalone implementation of V14's historical raw-delta controller. Given a Supertonic 3 style and authorized direction vectors, it applies `base + Σ(amount × scale × direction)` without token renormalization or rebuilding DP. Zero amounts preserve the original tensor values. No voice files, private embeddings, historical trained axes, external basis weights or model weights are included. This is an adaptation of the V14 method, not a release of the original trained Register axis or a single-WAV encoder.

## Quick start (Python 3.10+)
No third-party packages are needed for building and applying JSON axes. Install NumPy in your own environment only for optional NPZ import.

From the repository root:
```sh
cd v14-axis-toolkit
python3 axis_tool.py --help
python3 -m unittest -v test_axis_tool
```

### 1. Build a contrast axis
Prepare two style JSON files you have permission to use, representing the lower and higher ends of a chosen acoustic contrast. Ideally use multiple controlled pairs (same speaker, different intended attribute), and validate the contrast by listening. Files below are placeholders, not bundled assets.

```sh
python3 axis_tool.py build --pair low.json high.json --part ttl --out local_axis.json
```

Repeat `--pair LOW HIGH` to average signed differences. A difference between two arbitrary speakers is not automatically a pitch, timbre or emotion axis. The tool does not discover acoustic semantics on its own.

### 2. Apply your axis
```sh
python3 axis_tool.py apply --base base.json --axis local_axis.json 0.1 --out voice_plus.json
python3 axis_tool.py apply --base base.json --axis local_axis.json -0.1 --out voice_minus.json
python3 axis_tool.py apply --base base.json --axis local_axis.json 0 --out voice_control.json
```
Repeat `--axis FILE AMOUNT` for multiple controls. The output is a Supertonic-style JSON (TTL 1×50×256, DP 1×8×16). TTL-only changes leave DP untouched; choose `--part dp` for a DP contrast. No original file is overwritten. Extra metadata is dropped to avoid carrying private paths/identifiers. Zero-control preserves tensor values, not necessarily JSON formatting or metadata.

A conservative combined relative step cap of 0.10 per tensor rejects excessively large steps. It is a numerical safeguard, not an acoustic guarantee. Reduce the amount on rejection; experienced researchers may adjust `--max-relative-step` explicitly. Never interpret a numeric slider range as a validated safe perceptual range.

### 3. Import a locally held authorized V14-format NPZ direction
Optional NumPy required. For example, if your authorized local NPZ contains the historical key names:
```sh
python3 axis_tool.py import-npz --npz own_axes.npz --part ttl --direction-key axis_pitch_level --scale-key axis_pitch_level_projection_std --out local_register.json
```
Only the provided array and scale are imported; pickle loading is disabled. The NPZ itself is not distributed. Omit the scale key only for an already scaled step vector.

### 4. Listen with your existing local Supertonic 3 engine
Obtain the model separately under its applicable license. With the official Python package and local assets:
```python
import numpy as np
from supertonic import TTS
tts = TTS(model="supertonic-3", model_dir="YOUR_MODEL_DIRECTORY",
          auto_download=False)
style = tts.get_voice_style_from_path("voice_plus.json")
np.random.seed(42)
wav, _ = tts.synthesize("안녕하세요. 오늘도 좋은 하루 보내세요.",
                        voice_style=style, total_steps=8, speed=1.0, lang="ko")
tts.save_audio(wav, "local_preview.wav")
```
Compare minus/zero/plus on the same text and seed, then reserve different sentences/seeds for validation. Check pronunciation, noise, level-matched listening and voice identity. Do not publish unauthorized generated assets or derived directions.

## Verification and scope
December 11, 2026: 11 automated tests passed on MacBook Air M2. Additional local smoke checks passed for an official preset's schema, zero control, synthetic NPZ import, nonzero TTL change and unchanged DP. No new acoustic synthesis/listening was performed for this toolkit release. The synthesis snippet uses the previously verified official API; the snippet itself was not rerun. Historical V14 effects remain documented in [V14](../docs/v14.en.md) and the [research atlas](../docs/research-atlas.en.md). Input-space orthogonality does not imply acoustic disentanglement. This toolkit does not include an axis-search engine, calibrated semantic sliders, GUI, or model training.

Original research code is made publicly readable under the repository's existing publication policy; no new reuse license is granted by this update. See [data and attribution policy](../docs/policy.en.md).
