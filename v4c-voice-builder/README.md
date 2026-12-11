# V4-C Voice Builder — One-reference WAV research tool

[한국어](README.ko.md) · [Research lab](../README.md) · [Historical V4-C study](../docs/v4c.en.md)

A standalone command-line adaptation of the historical V3 + V4-C Studio. Start with one authorized reference WAV and its exact Korean transcript. V3 estimates a shared speaker-style TTL; V4-C refines it within a bounded neighborhood using teacher prosody. The generator weights and DP are fixed. This is not an exact reconstruction of an undisclosed reference encoder, nor a guarantee of voice fidelity.

## Setup

Verified in the existing Python 3.13 Mac M2 environment. Clone the whole repository: the sibling V71 differentiable backend and ST100 texts are required. Install mutually compatible torch, torchvision and torchaudio builds for your platform. Clean installs and all operating systems have not been validated.

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/v4c-voice-builder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_builder
```

Obtain these models separately under their applicable terms. The tool does not download models or bypass TLS verification.
- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3): root with onnx/ and voice_styles/.
- [WavLM-Large](https://huggingface.co/microsoft/wavlm-large): local Transformers model directory.
- [WavLM-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv): local speaker-verification model directory.

Prepare an authorized, clean, single-speaker WAV (0.25–40 seconds; several seconds recommended) and exact Korean transcript. Do not use this tool for impersonation or deception. References are converted to mono 44.1 kHz and quiet leading/trailing regions are trimmed. Transcript mismatches invalidate the same-text anchoring objective.

## 1. V3: shared TTL fitting from one WAV

```sh
python builder.py fit \
  --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large \
  --speaker-model /path/to/wavlm-base-plus-sv \
  --initial /path/to/supertonic-3/voice_styles/M1.json \
  --wav reference.wav --text "정확한 한국어 대본" \
  --device cpu --ssl-device cpu --steps 2000 --out v3.json
```

This is **not** V71's 72/8/20 split. V3 uses T001–T090, replacing T081 with the exact reference transcript. The other 89 texts are synthesized and compared with the same reference's speaker features, not 89 separately recorded WAVs. T091–T100 remain unused for fitting; the final reported SV score compares them against the same reference, not independent same-text recordings or unseen speakers.

Each Adam update accumulates two gradients:
- Cross-text: WavLM-base-plus-sv embedding cosine distance.
- Exact-text anchor: WavLM-Large hidden_states[3] pooled mean/std MSE + 0.15 × time-interpolated frame Smooth L1 + 0.25 × speaker cosine distance.
- Clip accumulated TTL gradient at 1.0 and update TTL only.

Defaults: LR 2e-4, NFE 6, speed 1.05, 2,000 steps. Start with --steps 1 --nfe 1. Non-CPU devices are experimental. The independent implementation uses a user-selected initial style and periodic intermediate style JSONs; it omits the historical exact optimizer resume, automatic preset selection, caches and evaluation dashboard. Starting from a saved style is not exact Adam resume.

## 2. V4-C: teacher-prosody refinement

```sh
python builder.py refine \
  --model /path/to/supertonic-3 \
  --base v3.json --teacher /path/to/supertonic-3/voice_styles/M1.json \
  --wav reference.wav --text "정확한 한국어 대본" \
  --device cpu --steps 100 --out final.json
```

The historical core is retained:
- Synthesize the exact transcript with the teacher at seeds 4901, 5002, 5103.
- Resize/rescale teacher pitch and energy shapes to source spread; average teachers and mix 90% teacher/10% source. Blend an additional 60% source into the final 22% of the contour.
- Two training seeds (4901/5103), differentiable autocorrelation F0 proxy, first/second differences, energy, ending, absolute pitch center/spread and inter-seed consistency.
- MSE tether weight 60, LR 2e-5, gradient clipping 0.35, absolute L2 change cap 0.12 and per-element cap 0.004. DP stays fixed.

Prosody proxies are experimental; neither naturalness nor speaker fidelity is guaranteed. The soft F0 range (65–350 Hz) and time alignment have limitations. The refinement stage does not need WavLM.

## 3. Synthesize

```sh
python builder.py synthesize \
  --model /path/to/supertonic-3 --style final.json \
  --text "오늘도 좋은 하루 보내세요." --out sample.wav
```

Native ONNX CPU synthesis writes a local WAV. Compare v3.json and final.json with matched text/seed and then held-out texts; inspect pronunciation, endings, noise, naturalness and identity consistency. Inputs and existing outputs are never overwritten. Long-text segmentation is outside this CLI's scope.

## Verification

```sh
python builder.py smoke --model /path/to/supertonic-3 --device cpu
```

December 11, 2026, MacBook Air M2: seven unit tests passed (hybrid teacher target, prosody gradients, L2/element caps, anchor loss, text split and silence rejection). A real V4-C update using only official M1/M3 presets passed: loss 17.553346, raw gradient norm 129.401443, TTL delta L2 0.002263. All three teacher seeds and two refinement seeds executed and the caps were satisfied. This loss is not a quality score and no listening improvement was demonstrated. onnx2torch emitted indexing deprecation warnings.

The same day, a real CPU V3 update using pretrained WavLM-Large, WavLM-base-plus-sv and official ST3 passed: loss 1.225525, raw gradient norm 3.877702 and TTL delta L2 0.022627. The two models were found in the retained Studio's local assets; no personal recordings were used. The script below packages the executed test as a CLI (the packaged script was not rerun separately).

```sh
python smoke_v3.py --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large --speaker-model /path/to/wavlm-base-plus-sv
```

The original Studio GUI, long-run performance, automatic initialization and exact resume are outside the release. A fresh full V3 2,000-step + V4-C 100-step training and independent listening evaluation were not performed.

## Publication and attribution

Code, tests and documentation only. No personal WAVs, styles, trained embeddings, checkpoints or model weights. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the original Studio MIT notice and [V71 notices](../v71-training/THIRD_PARTY_NOTICES.md) for upstream conversion attribution. Models and dependencies remain subject to their own terms. The lab's original publication policy is unchanged.
