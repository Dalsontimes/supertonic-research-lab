# ST154 training source — native PyTorch restoration of V71

[한국어](README.ko.md) · [Research report](../docs/st154.en.md) · [Existing public V71 trainer](../v71-training/README.md)

A command-line port of the shared-TTL training path used in ST152–154. Lab training source is published; personal recordings, learned styles, checkpoints and model weights are not included.

| File | Purpose |
|---|---|
| core.py | Style JSON, deterministic prompts/noise, WavLM prefix, loss, full differentiable CFG, MPS cleanup |
| train.py | Precompute reference features, optimize, evaluate, checkpoint and resume |
| prepare_manifest.py | Match authorized local WAVs to ST100 texts |
| synthesize.py | Official ONNX listening and linear gain |
| test_core.py | Six synthetic unit tests |
| requirements.txt | Observed local package versions |

## Required external native implementation

The native architecture is from [yentur/supertonic-v3-pytorch](https://github.com/yentur/supertonic-v3-pytorch), based on [chantysothy/supertonic-pytorch](https://github.com/chantysothy/supertonic-pytorch). **ST156 converts the verified official ONNX revision into all five compatible safetensors files.** No third-party converted-weight download is required. [Converter guide](onnx-converter/README.md).

Expected native directory:

```text
native-root/
  supertonic_v3.py
  models_base.py
  assets/
    unicode_processor.py
    unicode_indexer.json
    tts.json
    ...
  WEIGHTS/
    duration_predictor.safetensors
    text_encoder.safetensors
    vector_estimator.safetensors
    vocoder.safetensors
    cfg_tokens.safetensors
```

Separately obtain [official Supertonic 3](https://huggingface.co/Supertone/supertonic-3) ONNX modules, unicode_indexer.json, official M1 JSON and [WavLM-Large](https://huggingface.co/microsoft/wavlm-large). Respect each dependency's terms.

## Install

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/st154-training
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_core
```

Versions match the existing M2 environment (Python 3.11.7), not a clean-install certification. Wheel availability varies by platform.

## Build native weights from official ONNX

Run from the ST154 training directory, with fresh output paths and your actual official ONNX directory. The upstream commit is pinned to the verified architecture.

 ```sh
git clone https://github.com/yentur/supertonic-v3-pytorch.git native-upstream
git -C native-upstream checkout --detach 477d01b27cebfda933a97e61a39be365349aab24
mkdir native-root
cp native-upstream/supertonic_v3.py native-upstream/models_base.py native-root/
cp -R native-upstream/assets native-root/
python -m pip install -r onnx-converter/requirements.txt
python onnx-converter/convert_onnx.py convert \
  --mapping onnx-converter/mapping.json \
  --onnx /path/to/supertonic-3/onnx --out native-root/WEIGHTS
```

The converter rejects unverified ONNX revisions by SHA256. A real MPS preflight passed with this unmodified upstream architecture and locally converted weights. Set NATIVE below to your newly created native-root.

## Prepare and preflight

Supply authorized mono 44.1 kHz recordings T001.wav–T100.wav matching the repository's ST100 texts exactly. Replace the example paths with local paths. Do not publish the generated manifest, which contains local paths and audio hashes.

```sh
python prepare_manifest.py --wav-dir /path/to/authorized-wavs --out manifest.json
export NATIVE=/path/to/native-root
export ONNX=/path/to/supertonic-3/onnx
export WAVLM=/path/to/wavlm-large
export INITIAL=/path/to/supertonic-3/voice_styles/M1.json
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/preflight --preflight-only
```

Preflight does a real forward/backward without updating TTL. After it passes:

```sh
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/st154 --until 200
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/st154 --until 2000 --resume
```

MPS is the default. CPU is optional but not validated for long runs. Train on T001–T072, evaluate T073/T074; T081–T100 are not used for optimization or selection. Train NFE 5, eval NFE 16, initial LR 0.0002, clipping 1, seed 1701, frozen DP and model weights. Recovery states every 10 steps; style and evaluation at each 200 steps and requested final step. Resume rejects protocol changes. Public protocol differs from the historical private scripts; old resume.pt files are not directly compatible.

```sh
python synthesize.py --native-root "$NATIVE" --onnx-dir "$ONNX" \
  --style runs/st154/checkpoints/step_1400/style.json \
  --text "오늘은 새로운 이야기를 시작합니다." --out example.wav
```

Official ONNX listening requires the tokenizer source, but not native weights. 16 NFE at 44.1 kHz; fixed seed corresponding to prompt index 73 by default, linear gain; --raw saves float WAV.

## Verification and limits

- All Python source files passed syntax compilation.
- Six unit tests passed.
- Real M2/MPS preflight of the public port passed: WavLM prefix relative error 0.0, combined loss 0.6234882474, TTL gradient norm 28.35404968.
- The prior private implementation completed 2,000 updates. The public port has not yet undergone a full 2,000-update rerun or a real resume test.
- No clean-install, cross-platform, strict CPU/MPS gradient equivalence or generalized speaker-fidelity certification. The 6 GiB threshold triggers cleanup; it is not a hard peak limit.

Retain upstream attribution and applicable model/dependency terms. Existing [publication policy](../docs/policy.en.md) applies; no new blanket license is granted. Use authorized data and do not impersonate, bypass authentication or deceive.
