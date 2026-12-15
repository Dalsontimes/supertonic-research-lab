# Supertonic Research Lab

**Build and study custom voice styles for Supertonic 3 — locally.**

[한국어로 읽기](README.ko.md) · [Choose a tool](#choose-your-tool) · [Research findings](#what-we-found) · [Research archive](#research-library)

Independent research on voice embeddings, timbre and prosody. Started in August 2026 on Apple Silicon. Not an official Supertone project.

This repository provides research tools, Korean text prompts, and experimental findings. You supply your own authorized recordings or style JSON files and obtain the models separately. No ready-made custom voices, learned axes, audio or model weights are included.

## Latest research — ST154 (2026-12-15)

**[ST154 training source and setup](st154-training/README.md)** · Real M2/MPS preflight and six unit tests passed; [ST156 ONNX weight converter](st154-training/onnx-converter/README.md) reconstructs compatible weights directly from the verified official ONNX.

[Native PyTorch restoration of V71](docs/st154.en.md) · [한국어](docs/st154.ko.md). A local 2,000-update run retained the shared-TTL objective with a native PyTorch/MPS synthesis path and official ONNX listening. The lowest mean loss on two development prompts was 0.111864 at step 1400 (84.22% below initialization). Research report, not a standalone trainer release; held-out/multi-speaker evaluation and strict gradient equivalence remain unverified.

## Choose your tool

| What do you want to do? | What you need | Tool |
|---|---|---|
| Fit a voice style from **one recording** | One WAV + its exact Korean transcript; local ST3 and WavLM models | [V4-C Voice Builder →](v4c-voice-builder/README.md) |
| Fit a style using **many recordings** | 100 matching WAVs for ST100; local ST3 and WavLM-Large | [V71 Shared-TTL Trainer →](v71-training/README.md) |
| Change an **existing style JSON** | Your own authorized direction or contrasting style pairs | [V14 Axis Toolkit →](v14-axis-toolkit/README.md) |
| Prepare Korean research sentences | No model or audio required | [ST100-KO →](st100-ko/README.md) |

All three programs produce or modify Supertonic-compatible style JSON. The trainers optimize the style, not the full speech model. They are command-line research implementations, not an app or a turnkey voice-cloning service.

## How the tools fit together

![Workflow: one WAV via V3 and V4-C, or ST100 recordings via V71, produce a style JSON; optional V14 edits precede Supertonic synthesis](docs/figures/tool-workflow.en.svg)

## Get started

Clone the entire repository:

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab
```

**Already have style JSON?** V14 is the lightest entry point. Python 3.10+; JSON operations need only the standard library. There is no model download.

```sh
cd v14-axis-toolkit
python3 axis_tool.py --help
python3 -m unittest -v test_axis_tool
```

To change a style, create a contrast direction from two authorized styles, then apply a small signed amount:

```sh
python3 axis_tool.py build --pair low.json high.json --out axis.json
python3 axis_tool.py apply --base base.json --axis axis.json 0.1 --out new_voice.json
```

The three input style files are examples of files you provide, not bundled assets. A difference between arbitrary styles is not automatically a pitch or timbre axis. [Full V14 instructions](v14-axis-toolkit/README.md).

**Have recordings instead?** Install the trainer dependencies in a dedicated environment and obtain the [official Supertonic 3 model](https://huggingface.co/Supertone/supertonic-3) and applicable WavLM models. Start with the CPU smoke test in the corresponding guide before attempting long training.

- [One-WAV setup and training (V4-C)](v4c-voice-builder/README.md)
- [Multi-WAV setup and training (V71)](v71-training/README.md)

## The four projects

### 1. V4-C — one recording, two stages

V3 fits one shared voice style using speaker similarity on other Korean sentences and acoustic features from the exact transcript. V4-C then refines pitch and energy contours using three teacher seeds while limiting movement away from the V3 style. The duration condition (DP) stays fixed.

- **Input:** one authorized WAV, exact transcript, initial style and teacher style.
- **Output:** V3 and refined style JSON; a synthesis command for local WAV preview.
- **Status:** seven unit tests and separate real-model V3 and V4-C single optimizer updates passed on M2 CPU. Full long training, independent listening quality and exact optimizer resume are not validated/provided in this release.

[Use V4-C](v4c-voice-builder/README.md) · [Historical study](docs/v4c.en.md) · [한국어](v4c-voice-builder/README.ko.md)

### 2. V71 — multi-recording voice-style fitting

Fits one shared TTL tensor across multiple matched reference sentences. Combines WavLM-Large layer-4 mean/std loss with multi-resolution spectral loss; DP and generator weights remain frozen. Includes checkpointing, resume and a separate final-evaluation command.

- **Input:** authorized WAVs named T001.wav–T100.wav, matching ST100 texts and initial style.
- **Output:** style JSON, local optimizer checkpoints, development and final-evaluation metrics.
- **Status:** seven unit tests, a real ST3 spectral-only update and a separate tiny randomly initialized WavLM combined-loss gradient test passed. The full pretrained WavLM-Large V71 run was not revalidated in this release.

[Use V71](v71-training/README.md) · [Historical study](docs/v71.en.md) · [한국어](v71-training/README.ko.md)

### 3. V14 — explore the voice-style space

Build contrast directions from authorized style pairs, import your own NPZ directions, and apply signed TTL/DP changes without token renormalization. Zero controls preserve original tensor values. No original files are overwritten.

- **Input:** existing style JSON and your own directions or style pairs.
- **Output:** modified style JSON.
- **Status:** 11 automated tests passed; official preset structure checked. Historical learned axes are not distributed. Semantic axes are not automatically discovered; new listening validation is not claimed.

[Use V14](v14-axis-toolkit/README.md) · [Historical study](docs/v14.en.md) · [한국어](v14-axis-toolkit/README.ko.md)

### 4. ST100-KO — 100 Korean research prompts

Text-only corpus covering varied Korean speech, articulation, phrasing and delivery. The original 100 texts and IDs were preserved. V71 uses 72 fitting / 8 development / 20 held-out texts; V3 uses a different 90/10 text protocol with T081 replaced by the exact transcript.

[Read the guide](st100-ko/README.md) · [80 recovery/development prompts](st100-ko/train.tsv) · [20 held-out prompts](st100-ko/holdout.tsv) · [한국어](st100-ko/README.ko.md)

## What is a voice-style JSON?

| Field | Shape | Role |
|---|---|---|
| TTL | 1 × 50 × 256 (12,800 values) | Acoustic conditioning of the speech generator |
| DP | 1 × 8 × 16 (128 values) | Duration conditioning |

The tools work with these conditions while keeping Supertonic's generator weights frozen. TTL is not a simple, universally interpretable speaker vector.

## What we found

![Six findings and three conclusions — conceptual research overview](docs/figures/research-overview.en.svg)

| Evidence | Historical finding | Limit |
|---|---|---|
| V132 | TTL enters a Value path associated with fixed Key slots in the vector estimator. | Individual slot semantics unknown. |
| V72 | Different initializations can improve voice similarity without converging to identical TTL coordinates. | Multiple solutions are plausible, not mathematically proven. |
| V135 | Some local off-span directions were more sensitive than random perturbations. | No universal control axis established. |
| V136 / PCA | Small residual components may matter for audible timbre. | Oracle and listening observations; practical recovery unresolved. |
| V14 | Tested register and speaker directions produced audible changes. | Independence and transfer remain unproven. |
| V113–133 | Recognition features did not automatically align with synthesis coordinates. | Restricted-data unseen-speaker tests failed. |

**Research direction:** evaluate functional voice quality rather than exact recovery of a hidden encoder; study latent-space sensitivity instead of repeating preset mixing; test local control directions before claiming shared acoustic axes.

These are historical findings and research hypotheses, not six newly replicated experiments. See the [complete research atlas](docs/research-atlas.en.md) for provenance and negative results.

## Reproducibility at a glance

| Project | Verified locally on M2 | Not yet established |
|---|---|---|
| V4-C | 7 unit tests; V3 and V4-C real-model single updates | Full 2,000 + 100 step rerun, listening quality |
| V71 | 7 unit tests; ST3 spectral-only update; separate tiny WavLM gradient test | Full pretrained combined-objective rerun |
| V14 | 11 unit tests; preset JSON schema | Universal acoustic axes; new listening tests |
| ST100-KO | 100 original text records matched across two retained collections | Phoneme balance or broad representativeness |
| [ST02](docs/st02.en.md) | 28 finite, non-silent renders; zero clipping; matched-condition repeatability | Naturalness and unseen-speaker fidelity |

Test counts refer to the documented individual suites, not full end-to-end quality certification. CPU smoke tests were performed in an existing Mac environment; clean installations and all MPS/CUDA/OS combinations have not been certified. Research use requires independent validation.

## Research library

The August–December 2026 archive indexes 884 immediate experiment entries, 200 numeric validation-prefix families and 1,253 bounded-depth evidence files. These are inventory counts, not independently verified experiment counts.

| Topic | English | 한국어 |
|---|---|---|
| Complete research atlas | [Read](docs/research-atlas.en.md) | [읽기](docs/research-atlas.ko.md) |
| Architecture and representation | [Read](docs/architecture.en.md) | [읽기](docs/architecture.ko.md) |
| Findings and negative results | [Read](docs/findings.en.md) | [읽기](docs/findings.ko.md) |
| Apple Silicon and reproducibility | [Read](docs/reproducibility.en.md) | [읽기](docs/reproducibility.ko.md) |
| ST02 official-preset benchmark | [Read](docs/st02.en.md) | [읽기](docs/st02.ko.md) |
| Numerical examples | [Read](docs/examples.en.md) | [읽기](docs/examples.ko.md) |
| Ethics, data and attribution | [Read](docs/policy.en.md) | [읽기](docs/policy.ko.md) |

Additional [original analysis modules](backend/analysis/) cover acoustic metrics, TTL/DP variance, punctuation pauses and probe aggregation.

## Rights and responsible use

Use only recordings and styles for which you have the necessary permissions. Do not impersonate people, bypass authentication or create deceptive speech. Personal audio, styles, learned direction vectors, checkpoints and weights remain excluded.

Original lab contributions are publicly readable; no new blanket reuse license has been granted. The attributed MIT-derived portions retain their applicable notices ([V71](v71-training/THIRD_PARTY_NOTICES.md), [V4-C](v4c-voice-builder/THIRD_PARTY_NOTICES.md)). Models and dependencies have separate terms. See [publication policy](docs/policy.en.md).

Upstream: [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) · [Official archived code](https://github.com/supertone-oss-archive/supertonic) · [supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed) · [Embeddings Trainer](https://github.com/Saganaki22/supertonic_embeddings_trainer).
