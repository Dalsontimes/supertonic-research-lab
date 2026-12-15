# ST156 — Official Supertonic 3 ONNX to native PyTorch weights

[한국어](README.ko.md) · [ST154 training setup](../README.md)

The converter reconstructs five safetensors files from four official ONNX graphs, without downloading third-party converted weights. The mapping is revision-specific and contains tensor names, shapes, transformations and SHA256 checksums, not model parameter arrays.

## Usage

Obtain the official model assets from [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) under their applicable terms. The four ONNX files must match the hashes in mapping.json. Use a new output directory; never overwrite a working model.

```sh
python -m pip install -r requirements.txt
python convert_onnx.py convert --mapping mapping.json \
  --onnx /path/to/official/onnx --out /path/to/new/WEIGHTS
```

See [ST154 setup](../README.md) for obtaining the separately maintained native architecture and using the generated weights. The tested upstream source is [yentur/supertonic-v3-pytorch at 477d01b](https://github.com/yentur/supertonic-v3-pytorch/tree/477d01b27cebfda933a97e61a39be365349aab24), based on [chantysothy/supertonic-pytorch](https://github.com/chantysothy/supertonic-pytorch). No third-party code or model weights are redistributed here.

## Verified results, 2026-12-15

| File | Tensors | Elements |
|---|---:|---:|
| duration_predictor.safetensors | 98 | 864706 |
| text_encoder.safetensors | 147 | 9013760 |
| vector_estimator.safetensors | 358 | 64030048 |
| vocoder.safetensors | 104 | 25338419 |
| cfg_tokens.safetensors | 3 | 25856 |
| Total | 710 | 99272789 |

666 identity/reshape mappings and 44 transposes; 709 initializer sources and one Constant source. All five output files matched the installed reference files byte-for-byte. A second conversion using the compact publication map and an unmodified pinned upstream architecture also produced identical weights. Real M2/MPS ST154 preflight passed using that clean architecture: prefix error 0.0, loss 0.6234882473945618, TTL gradient norm 28.354049682617188. No optimizer update was made.

## For researchers

audit_tensors.py compares existing lawfully obtained reference weights against ONNX initializers and constants by exact byte hashes. The make-map subcommand produces a mapping from its audit. These steps are **not required** for ordinary conversion. This is not a general arbitrary ONNX-to-PyTorch compiler: an unrecognized revision is rejected. A clean installation on another machine, full training and ONNX/native gradient equivalence are not certified.

The original architecture implementation and model terms remain separate. Do not redistribute model weights unless permitted. See the lab's [publication policy](../../docs/policy.en.md).
