# Third-party attribution

The ONNX-to-PyTorch conversion compatibility approach follows [Gyeongmin Kim's supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed) (MIT). The local historical implementation used related techniques: in-memory shape inference, removing unused trailing Clip inputs, and targeting opset 17. This adaptation uses the official Supertonic Python tokenizer and independently implemented training orchestration. No upstream source tree, recordings, models or weights are bundled. The original copyright and permission notice for the conversion approach is reproduced below.

MIT License

Copyright (c) 2026 Gyeongmin Kim

src/text_tokenizer.py is derived from the SupertonicTTS release
(https://github.com/supertone-inc/supertonic), Copyright (c) Supertone Inc.,
also under the MIT License.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Separately obtained models and packages

- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) — Supertone. Follow the applicable model card/license (distinct from code licensing).
- [WavLM-Large](https://huggingface.co/microsoft/wavlm-large) — Microsoft. Follow the applicable model card/license.
- [onnx2torch](https://github.com/ENOT-AutoDL/onnx2torch), PyTorch, ONNX, onnxslim, Transformers, NumPy, librosa, SoundFile, and official Supertonic package are separate dependencies with their own terms.

The existing lab publication policy applies to original lab contributions; the MIT notice above applies to the upstream-derived approach and is not a new blanket license for the entire repository.
