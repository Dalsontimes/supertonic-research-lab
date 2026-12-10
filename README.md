# Supertonic Research Lab
Independent research on local text-to-speech, speech representation and reproducible evaluation.
[한국어](README.ko.md)

This is an independent documentation-first research archive, not an official Supertone project. Research began in August 2026 on Apple Silicon. We share technical knowledge, including unsuccessful experiments, without distributing recordings, speaker profiles, voice embeddings, trained weights, or third-party source code.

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
## Runnable examples
[English guide](docs/examples.en.md) · [한국어 안내](docs/examples.ko.md)

The numerical demonstrations use only Python's standard library.

## Original research analysis modules
Selected pre-existing Voice Lab analysis files are available under [backend/analysis](backend/analysis/): acoustic metrics, TTL/DP variance decomposition, punctuation-pause measurement and probe aggregation. The original research tests are included. These modules require Python 3.11+, NumPy, librosa, SoundFile and pytest for tests. No audio recordings, model weights or speaker embeddings are bundled.
These are historical methodological summaries, not downloadable voice presets or trained models.
Historical controlled-preset experiments are not evidence of accurate reproduction of unseen human speakers. No new synthesis or training was performed for this documentation release. The archive deliberately contains no voice assets or executable model.

Upstream: [Supertonic 3 model card](https://huggingface.co/Supertone/supertonic-3) · [Official archived code](https://github.com/supertone-oss-archive/supertonic).

Original documentation and selected research source files are made publicly readable; no additional reuse license is granted pending the owner's selection. Third-party licenses remain applicable independently.
