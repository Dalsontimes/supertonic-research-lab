# V4-C — Separate evaluation of timbre and prosody
[한국어](v4c.ko.md) · [Lab index](../README.md)

## Research question
V4-C is an internal baseline organized into a separate research interface in late August 2026. It explored whether timbre consistency and natural prosody could be improved together under limited reference conditions. It is not a version name of the public model.

## Historical observations
- Acoustic representation and prosodic conditioning required separate evaluation.
- A candidate with improved prosody did not necessarily have richer timbre.
- Some long utterances became less natural toward the end. Segmentation informed by punctuation and length sometimes helped, while excessive segmentation also sounded unnatural.
- A more compact representation could discard perceptually important information.

## Shareable evaluation framework
Compare a candidate and baseline with matched text and synthesis settings; record naturalness, pronunciation, duration, continuity and noise separately. Distinguish short and long utterances and treat segmentation as a separate variable. Avoid prematurely merging timbre and prosody into a single score.

## Limitations and release scope
V4-C is based on limited internal cases and does not establish independent unseen-speaker validation or universal superiority. No settings for reproducing a particular voice, reference material, actual style values, weights, speaker-specific assessments or audio are distributed. This release includes research design and lessons only; the experiments were not rerun.

## Standalone implementation
[V4-C Voice Builder](../v4c-voice-builder/README.md) implements the one-reference V3 and teacher-prosody V4-C objectives. See its guide for tested scope, differences from the historical Studio and usage conditions.
