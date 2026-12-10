# Apple Silicon and reproducibility
[한국어](reproducibility.ko.md) · [Index](../README.md)

## Device placement
With the limited unified memory of a MacBook Air M2, moving every operation to the GPU is not always optimal. Historical local modifications of an external Supertonic 2 implementation benefited from separating MPS and CPU workloads. This is not a Supertonic 3 benchmark.

## Reproducibility record
- Model name, version and official asset hashes
- OS, Python, PyTorch, ONNX Runtime and feature-extractor versions
- CPU/MPS placement, execution settings and random seeds
- Setup versus execution time and peak-memory measurement method
- Failure conditions, comparison baseline and acceptance criteria

Changes in feature-extraction libraries may affect measurements even for identical inputs. Pin the runtime and treat other versions as separate experiments.

## Benchmark design
Real-time factor (RTF) is synthesis time divided by generated audio duration. Separate cold starts from warmed execution, report sample count, median and variation, and specify whether downloads or output writes are included. Cross-model rankings require matched hardware and settings.

## Verification scope
This release explains environment design and historical lessons. It does not contain audio, model weights or training state, and is not a reproducible synthesis-quality or latency release.
