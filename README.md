# Supertonic Research Lab
Independent research on local text-to-speech, speech representation and reproducible evaluation.
[한국어](README.ko.md)

This is an independent documentation-first research archive, not an official Supertone project. Research began in August 2026 on Apple Silicon. We share technical knowledge, including unsuccessful experiments, without distributing recordings, speaker profiles, voice embeddings, trained weights, or third-party source code.

## Key discoveries and conclusions

![Research overview: six findings, three conclusions, TTL structure and conceptual latent-space diagrams](docs/figures/research-overview.en.svg)

### Six findings

| Evidence | Finding | Scope |
|---|---|---|
| V132 | TTL is a 50 × 256 acoustic Value bank associated with fixed Key slots. | Graph analysis; individual slot meanings remain unresolved. |
| V72 | Distinct initialization paths can improve voice similarity without converging to the same TTL coordinates. | Multiple functional solutions are plausible, not mathematically proven. |
| V135 | Some off-span directions are much more sensitive to voice changes than random perturbations. | Historical local experiments; not a universal axis. |
| V136 / PCA | Small residual components can influence voice characteristics. | Oracle and listening observations; deployment remains unresolved. |
| V14 | Tested register and speaker directions produced audible changes. | Historical listening evidence; independence and transfer are unproven. |
| V113–133 | Speaker-recognition features do not automatically map to synthesis coordinates. | Restricted-data generalization gates failed. |

### Three conclusions

1. Evaluate functional voice quality and identity rather than treating exact recovery of an undisclosed TTL as the sole objective.
2. Prioritize latent-space interpretation and sensitivity over repeating preset interpolation or clone optimization.
3. Investigate local acoustic coordinate systems first; test shared axes using independent anchors, texts and seeds.

These findings summarize historical experiments, not six new experiments. The diagrams are conceptual; the local-coordinate interpretation is a research hypothesis. No general one-WAV encoder or universal acoustic axes have been demonstrated. [Detailed research atlas](docs/research-atlas.en.md) · [New ST02 benchmark](docs/st02.en.md).

## Research archive update — 2026-12-11

[Complete research atlas (English)](docs/research-atlas.en.md) · [한국어 연구 총람](docs/research-atlas.ko.md)

The new atlas covers the historical research families, negative results, architecture, latent geometry, and next questions. It indexes the findings from 884 immediate experiment entries, 200 numeric validation-prefix families and 1,253 bounded-depth evidence files; these are inventory counts rather than verified experiment counts.

[ST02 — actual public-preset benchmark](docs/st02.en.md) · [한국어 실측 기록](docs/st02.ko.md): 28 finite, non-silent outputs, zero observed clipping, and exact same-condition waveform repetition on the tested runtime. No listening or unseen-speaker success is claimed.

## Research library
| Topic | English | 한국어 |
|---|---|---|
| Architecture and representation | [Read](docs/architecture.en.md) | [읽기](docs/architecture.ko.md) |
| Experimental findings and limitations | [Read](docs/findings.en.md) | [읽기](docs/findings.ko.md) |
| Apple Silicon and reproducibility | [Read](docs/reproducibility.en.md) | [읽기](docs/reproducibility.ko.md) |
| Ethics, data and attribution | [Read](docs/policy.en.md) | [읽기](docs/policy.ko.md) |
 
## Core research baselines
| Baseline | English | 한국어 |
|---|---|---|
| V71 — Timbre-quality evaluation | [Read](docs/v71.en.md) | [읽기](docs/v71.ko.md) |
| V14 — Controllable acoustic attributes | [Read](docs/v14.en.md) | [읽기](docs/v14.ko.md) |
| V4-C — Timbre and prosody | [Read](docs/v4c.en.md) | [읽기](docs/v4c.ko.md) |
## ST100-KO Korean research prompts

[**100 original Korean prompts and evaluation guide**](st100-ko/README.md) · [한국어 설명](st100-ko/README.ko.md)

The historical V71 text set retains 80 recovery/development prompts and 20 held-out prompts. Its training protocol further reserves T073–T080 for checkpoint selection (72/8/20). No voice assets or speaker metadata are included.

[80 recovery/development prompts](st100-ko/train.tsv) · [20 evaluation prompts](st100-ko/holdout.tsv)

## V71 Shared-TTL Trainer

[**Runnable V71 training implementation**](v71-training/README.md) · [한국어 학습 안내](v71-training/README.ko.md)

Reimplements historical shared-TTL optimization with frozen ST3 and WavLM, pooled layer-4 statistics and multi-resolution spectral loss. Uses the ST100 72 fitting / 8 development / 20 final evaluation split. Supports checkpointing, resume and JSON export. Seven unit tests and a real-model spectral-only TTL update passed on M2 CPU; full pretrained WavLM-Large training is not yet revalidated. No model or voice assets are included.

## V4-C Voice Builder

[**One-reference V3 + V4-C research tool**](v4c-voice-builder/README.md) · [한국어 안내](v4c-voice-builder/README.ko.md)

Fit a shared TTL using one authorized WAV and exact Korean transcript, then refine the prosody with three teacher seeds and bounded TTL updates. Seven unit tests and separate real-model CPU V3 (pretrained WavLM-Large and speaker verification) and V4-C updates passed; full training and listening quality have not been revalidated. No audio or learned styles are included.

## V14 Axis Toolkit

[**Try the standalone V14 toolkit**](v14-axis-toolkit/README.md) · [한국어 사용법](v14-axis-toolkit/README.ko.md)

Build local contrast directions from authorized style pairs, import your own NPZ axes, and apply signed raw TTL/DP changes without token renormalization. Python standard library for JSON operations; 11 automated tests passed on M2. Historical learned axis data and voice assets are not included. No automatic semantic-axis discovery or new listening validation is claimed.

## Runnable examples
[English guide](docs/examples.en.md) · [한국어 안내](docs/examples.ko.md)

The numerical demonstrations use only Python's standard library.

## Original research analysis modules
Selected pre-existing Voice Lab analysis files are available under [backend/analysis](backend/analysis/): acoustic metrics, TTL/DP variance decomposition, punctuation-pause measurement and probe aggregation. The original research tests are included. These modules require Python 3.11+, NumPy, librosa, SoundFile and pytest for tests. No audio recordings, model weights or speaker embeddings are bundled.
These are historical methodological summaries, not downloadable voice presets or trained models.
Historical controlled-preset experiments are not evidence of accurate reproduction of unseen human speakers. The original historical documentation release did not rerun those experiments. ST02 was newly executed with official presets only; no new training was performed. The archive deliberately contains no voice assets or executable model.

Upstream: [Supertonic 3 model card](https://huggingface.co/Supertone/supertonic-3) · [Official archived code](https://github.com/supertone-oss-archive/supertonic).

Original documentation and selected research source files are made publicly readable; no additional reuse license is granted pending the owner's selection. Third-party licenses remain applicable independently.
