# Synthesis architecture and speech representation
[한국어](architecture.ko.md) · [Index](../README.md)

## Four inference stages
The published ONNX pipeline separates four modules. The duration predictor estimates utterance length from text and conditioning. The text encoder maps input to conditioned representations. The vector estimator iteratively refines acoustic latents given those conditions and length. The vocoder produces the waveform from the latents. This is a conceptual description of public inference, not a reconstruction of the undisclosed training architecture.

## Representation separation
Published style tensors have shapes [1, 50, 256] for TTL and [1, 8, 16] for DP. TTL participates in acoustic conditioning, while DP participates in duration conditioning. Timbre, pace and intonation interact; they are not assumed to be fully independent. Equal tensor shapes across model versions do not imply compatible coordinate systems.

## Evaluation principles
Representation similarity, duration error, pronunciation error and naturalness are distinct measures. High cosine similarity does not guarantee good listening quality. Record model versions, random seeds, synthesis settings and feature-extractor versions; vary one factor at a time when isolating module effects.

## Safe experiments
Random dummy tensors can test shapes, dtypes and finite values without real speaker data. Such checks verify interfaces, not sound quality or speaker reproduction. No actual representation values, weights or audio are included here.

References: [Supertonic 3 model card](https://huggingface.co/Supertone/supertonic-3), [public code](https://github.com/supertone-oss-archive/supertonic).
