# Supertonic 3 Research Atlas — August–December 2026
[한국어](research-atlas.ko.md) · [Index](../README.md)

An independent Apple Silicon M2 research archive, not an official Supertone project. This atlas organizes historical internal reports and the December 11 audit: 884 immediate experiment entries, 200 distinct numeric validation-prefix families, and 1,253 indexed evidence documents/results within a bounded depth. These are inventory counts, not independent experiment or success counts. The historical corpus was not rerun. Recordings, personal styles, trained weights, identifiable results and material of uncertain rights are excluded.

## 1. Questions
Can a frozen public Supertonic 3 model support interpretable, controllable and useful acoustic representations? Exact reconstruction of the undisclosed reference encoder, functional voice approximation and creation of original character voices are different objectives. TTL is a [1,50,256] acoustic condition (12,800 values); DP is a [1,8,16] duration condition (128 values). V71, V14 and V4-C are internal baselines, not official model releases. Coordinate recovery, speaker similarity and perceptual quality must be evaluated separately.

## 2. Timeline
| Period | Research | Historical outcome |
|---|---|---|
| Aug 7–9 | Architecture, NANSY++ lineage, inverse problem, attention/prosody | Hypotheses and experimental infrastructure |
| Aug 8 | Five-utterance acoustic feature inversion, TTL/DP JSON and synthesis | Controlled-condition implementation; no unseen-speaker proof |
| Aug 12–17 | Vocoder, temporal failure, gradient tracing, long TTL optimization | V71 listening baseline; limited DP recovery |
| Aug 17–20 | V14 timbre/register axes, V17 candidate expansion | Audible changes along some directions; artifacts at large displacements |
| Aug 20–23 | V72 multistart, Blue/Qwen/Seed-VC/OpenVoice | No demonstrated unique coordinates; external conversion insufficient |
| Aug 22–26 | Latent filling, radius, leaveout/keep50, K/V, native inversion, sparse support | Negative transfer findings and local sensitivity clues |
| Aug 26–Sep 4 | One-WAV baseline, V4-C prosody, PCA residuals, long text | Compression can remove perceptual richness |
| Sep 3–11 | Denoising, acceleration, character dialogue, KorvaTTS, fly-inspired sparse coding | Comparative tools and negative results retained |
| Sep 20 | Stop decisions and cleanup | Preserve provenance rather than redundant assets |
| October | M2 PyTorch/MLX/Rust and voice tools | Runtime-specific validation needed |
| Dec 10–11 | Bilingual knowledge release, ST01 audit, ST02 public-preset benchmark | New baseline completed; latent exploration remains a hypothesis |

## 3. Research families
| Family | Methods | Findings and limits |
|---|---|---|
| Architecture | TTL/DP, NANSY++ lineage, text embedding, attention, CFG, VE trajectory and causal switching | Historical released-graph analysis found TTL entering a Value path associated with fixed Keys in the vector estimator. Individual slot semantics remain unknown. |
| Initial inversion | Five canonical utterances, MFCC/F0/active span, ridge/PCA, token-wise spherical teacher interpolation, feature runtime drift | Controlled reconstruction and synthesis are feasible; feature extraction version matters; real-speaker generalization not demonstrated. |
| V71/V72 | Long TTL optimization, multistart and common-initialization geometry, multiple utterances/holdout | V71 was the internal listening reference. Different starting points need not approach a single coordinate. Common initialization alone did not solve unseen transfer. |
| V14 | Register, speaker directions, common delta, gender, basin, PC axes, zero control | Some directions produced audible effects. Large moves caused artifacts; independent universal semantic axes not established. |
| V4-C | Single-WAV optimization, teacher prosody, long-text segmentation, V4D/E/F comparisons | Restricted reference baseline; prosody and rich timbre are different goals. |
| Latent geometry | PCA and residuals, token ablation, keep50/leaveout, radius, latent filling, local Jacobian, off-span perturbation | Low-rank compression does not guarantee quality. Random and output-sensitive directions behave differently. |
| Native inversion | V135 flow velocity, terminal latent shooting, trajectory and waveform fitting | Lower loss did not necessarily recover the source TTL. This is not a mathematical proof of non-injectivity. |
| Sparse support | V136 oracle projection, local supports, pairs/triples, non-oracle coefficients | Small corrections can matter; singular-value rank is not perceptual importance. Oracle corrections are unavailable in real deployment. |
| External features | WavLM, ECAPA, x-vector, BlueCodec, FACodec, Qwen | Discriminative speaker representations are not automatically aligned with ST3 style coordinates. |
| Generalization | V113–126 mappings, V127–128 additive bridges, V130–132 reference K/V, V133–134 synthetic inversion | Limited-data unseen-transfer gates failed. Reusing training anchors is not an independent speaker test. |
| Other follow-ups | V137–149 latent locators, V150–181 axes/residual gradients, V182–218 single-WAV/prosody/seed, V220–222 trajectory | Documented research branches, not an independently verified verdict for every variant. |
| Quality | F0, spectra, resonance proxies, duration, RMS, pauses, denoising, vocoder | Metrics and listening can disagree. Use equal-RMS comparisons and matched texts/seeds. |
| Bio-inspired | Sparse random expansion, k-winner pattern separation and perturbation | Greater separation margins on limited paired styles, but fragile under some missing-token/noise conditions. Not a connectome simulation or general performance advantage. |
| Deployment | ONNX CPU, split MPS/CPU, MLX, Rust, Android reading | Measure the actual runtime and device; distinguish upstream results from local M2 results. |

## 4. Negative results are evidence
- Do not use a single coordinate or speaker cosine as proof of voice fidelity. Multistart solutions and imperfect objective identifiability motivate output-space tests.
- Split speakers/anchors before deriving synthetic interpolation data. An unseen recording of a known training anchor is not an unseen speaker.
- Separate validation and candidate selection. Test held-out text, seeds, independent metrics, pronunciation and level-matched listening.
- Oracle latent corrections reveal sensitivity; they do not establish a deployable inverse.
- Respect the stop decisions for V113–126 exact mappings and V127–128 additive bridges. V131/132 showed that a modifiable K/V path is not sufficient to produce stable speaker-dependent values. Do not merely increase step count/rank or change losses without new evidence.
- V133 demonstrated a restricted known-anchor inverse signal; strict leave-speaker-out generalization failed. V135/V136 provide local sensitivity clues rather than a solved encoder.
- V14's historical audible effects are a useful starting point, not proof of universal disentanglement.

## 5. Next direction
Explore latent space instead of repeating preset mixing or voice cloning. Hold the model fixed, perturb locally with norm-matched controls, test several texts and seeds, reserve independent anchors, and distinguish local voice-specific from shared acoustic directions. A quality-diversity archive may help discover distinct natural-sounding regions; it is a proposed experiment, not an achieved result. V71 and V4-C remain comparative baselines.

[New public-preset benchmark](st02.en.md) · [Data and attribution policy](policy.en.md)

## 6. Upstream references
[Supertonic 3](https://huggingface.co/Supertone/supertonic-3), [official archived code](https://github.com/supertone-oss-archive/supertonic), [Gyeongmin Kim's supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed), [David Valin's Rust implementation](https://github.com/DavidValin/supertonic3-tts), [ST3 voice clone](https://github.com/saurabhv749/supertonic3-voice-clone), [PyTorch port](https://github.com/chantysothy/supertonic-pytorch), [Embeddings Trainer](https://github.com/Saganaki22/supertonic_embeddings_trainer), [KorvaTTS](https://github.com/dogenthq/KorvaTTS).
External implementations are acknowledged, not redistributed or claimed as original work. Internal source records remain private. This is a historical synthesis, not an independently replicated paper.
