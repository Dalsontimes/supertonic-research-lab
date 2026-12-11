# V71 Shared-TTL Trainer — Supertonic 3
[한국어](README.ko.md) · [Research lab](../README.md) · [ST100 prompts](../st100-ko/README.md)

A standalone reimplementation of the historical V69/V71 training method. Freeze the speech generator and WavLM, optimize one shared TTL (1×50×256, 12,800 values) over many utterances with Adam, and keep DP (1×8×16) fixed at the initial style. Only use authorized reference audio and the published ST100 prompts.

## Setup
The local research environment used Python 3.13. Requirements record the main local dependency versions; clean installs across operating systems have not been verified. Choose compatible PyTorch/torchvision builds for your system.

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/v71-training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_train
```

Obtain [official Supertonic 3](https://huggingface.co/Supertone/supertonic-3) and [Microsoft WavLM-Large](https://huggingface.co/microsoft/wavlm-large) separately under their applicable terms. No model download is initiated by the trainer. The Supertonic directory needs onnx/tts.json, unicode_indexer.json, the four ONNX modules and voice_styles/. The WavLM directory must be readable by Transformers (config.json and model weights).

Prepare authorized references for the [ST100 prompts](../st100-ko/), from the same speaker under reasonably consistent recording conditions. Name the files T001.wav through T100.wav. Obtain permission for recording, synthesis, training and distribution; do not use the tool for impersonation or deception.

## Real-model smoke test
```sh
python train.py smoke --model /path/to/supertonic-3 --device cpu
```
One real-model spectral-only forward/backward/update using local official M1/M3 presets and one short sentence. No WavLM or newly saved voice assets.

## Train
```sh
python train.py train \
  --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large \
  --initial /path/to/supertonic-3/voice_styles/M1.json \
  --audio /path/to/authorized-wavs \
  --device mps --wavlm-device cpu \
  --steps 2000 --every 80 --out runs/voice01
```
MPS is available as an option, but this release's real-model smoke test used CPU. CPU/CUDA may be selected explicitly; other devices and long MPS runs are unverified. Start small (e.g. --device cpu --steps 1 --every 1). WavLM-Large is memory-intensive. The explicit --spectral-only option is an ablation, not the historical combined V71 objective.

## Defaults
| Item | Value |
|---|---|
| Optimized | shared TTL only; DP and models frozen |
| Adam LR | 0.0002 |
| Objective | temporal mean/std MSE of WavLM hidden_states[4] + 0.25 × spectral distance |
| Spectrum | RMS normalization, FFT 512/1024/2048, cosine distance on log-magnitude mean/std shape |
| Training/evaluation NFE | 5 / 16 |
| Seed | 1701 plus deterministic per-prompt seed |
| Gradient clipping | 1.0 |
| Fit/development/final evaluation | T001–072 / T073–080 / T081–100 |

Some historical V71 runs used only T073/T080 for checkpoint selection. This release uses all eight development prompts, a user-chosen initial style, configurable checkpoint intervals and CPU STFT. It does not promise bit-identical historical replay.

## Resume and evaluation
The run folder includes config.json with model and fitting/development reference hashes and settings. Each step_00080 etc. contains Supertonic-compatible style.json, selection.json and state.pt (Adam/scheduler state). Resume only your own trusted local checkpoint; existing files are not overwritten. To resume, repeat the original training command and settings with the same --out and --resume runs/voice01/step_00080/state.pt plus a larger --steps target. Use an actual existing checkpoint. Initial output directory must not exist; parents are created automatically.

Choose and freeze the final style using only development scores/listening before opening the final references.

```sh
python train.py evaluate \
  --model /path/to/supertonic-3 --wavlm /path/to/wavlm-large \
  --audio /path/to/authorized-wavs --device cpu \
  --style runs/voice01/step_02000/style.json --out holdout_report.json
```
Match the training objective, seed, speed and eval-nfe. Only T081–100 audio is opened by evaluate. Do not tune or select a checkpoint using this set. Reported losses do not establish speaker fidelity; separate listening and independent speaker/text tests are necessary.

## Verified scope
December 11, 2026, MacBook Air M2 16GB: seven unit tests passed (split, sampling order, spectral gradients, statistics loss, style round trip, prompt schema, Adam resume). Real local official ST3 ONNX conversion and CPU spectral-only forward/backward/TTL update passed (loss 0.107641, gradient norm 0.591862). A separate tiny randomly initialized WavLM was saved/reloaded locally and passed layer-4 pooling and combined-loss backpropagation. This does not validate pretrained Large or voice quality. Pretrained WavLM-Large weights were not found locally; a full combined-objective 2,000-step run was not executed. ORT/PyTorch numerical parity was not independently established. onnx2torch emitted indexing deprecation warnings. See [historical V71 evidence](../docs/v71.en.md) for the original results.

## Publication scope and attribution
Only original implementation, methodology and tests are published. No recordings, personal styles, learned axes, weights or checkpoints. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the MIT attribution of the conversion approach and separate model/package terms. The existing lab publication policy remains unchanged.
