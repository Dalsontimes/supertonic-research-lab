# ST100-KO — 100 Korean Speech-Embedding Research Prompts
[한국어](README.ko.md) · [Research lab](../README.md)

## Purpose
ST100 is the Korean utterance set used in the historical V71 Supertonic 3 voice-embedding research. It was designed to observe varied speech conditions for a speaker and to evaluate whether optimized styles generalize beyond the fitting sentences. This release contains **text only**: no audio, speaker names, personal styles, collection metadata, embeddings or model weights.

## Files
| File | IDs | Count | Intended role |
|---|---|---:|---|
| [train.tsv](train.tsv) | T001–T080 | 80 | Recovery and development (72 fit + 8 selection) |
| [holdout.tsv](holdout.tsv) | T081–T100 | 20 | Unused-sentence evaluation |

UTF-8 tab-separated files have the header id and text. IDs, original Korean text and punctuation are retained. Only text was extracted from four 25-item batches of the historical ST100_V10_LOW_MEMORY_BATCH25 manifests. The complete set matched across two retained Korean collections. The historical fit/holdout split is preserved.

## Prompt design
- T001–T030: vowels, nasality, breath, fricatives/consonants, timbre continuity, short and long utterances, phonation and delivery.
- T031–T050: vowel contrasts, articulation and resonance, Korean plain/aspirated/tense consonant contrasts, continuous speech.
- T051–T060: questions, exclamations, statements, intonation, punctuation, pauses and long sentences.
- T061–T070: listening probes concerning register versus timbre, brightness, thickness, breathiness, roughness, density and resonance.
- T071–T080: dialogue, announcements, explanations, narrative, numbers, mixed English and place names.
- T081–T100: separate evaluation prompts covering related speech conditions but reserved from fitting.

These categories describe prompt content; they do not establish that the text instructions independently control acoustic attributes. This is not a statistically validated phoneme-balanced or representative corpus of Korean.

## Suggested evaluation protocol
1. Prepare authorized recordings or generated references for each prompt from the same speaker/style, controlling recording and delivery conditions where practical.
2. Fit only on T001–T072. Reserve T073–T080 for checkpoint selection/development; historical V71 runs sometimes used only T073 and T080. Exclude T081–T100 from fitting, checkpoint selection and hyperparameter tuning.
3. Evaluate the final frozen candidate on T081–T100 against paired references and baselines. Match text and seed for controlled comparisons. Use level-matched listening, pronunciation, F0, duration/pauses, spectra and multiple speaker-similarity measures.
4. For unseen-speaker generalization, additionally split speakers independently. The 72/8/20 protocol tests sentence generalization, not unseen-speaker transfer.
5. If the public holdout prompts have already informed repeated selection, prepare fresh evaluation prompts rather than claiming an independent final test.

## Scope and attribution
The exact historical ST100 research text was extracted from the retained manifests. Its recorded use was verified; original authorship history and all rights have not been independently established. No new training or acoustic performance test was performed in this release. Text alone cannot create voice embeddings: a separate optimizer and authorized reference audio are required. No voice fidelity or universal generalization guarantee is made.

[Historical V71 research](../docs/v71.en.md) · [Research atlas](../docs/research-atlas.en.md) · [Data and attribution policy](../docs/policy.en.md). The existing publication policy remains unchanged; this release grants no new separate dataset reuse license.

### V71 trainer
[Standalone training implementation](../v71-training/README.md). The manifest's 80/20 recovery/holdout split is retained in the TSV files; the V69/V71 optimizer uses 72/8/20 internally.
