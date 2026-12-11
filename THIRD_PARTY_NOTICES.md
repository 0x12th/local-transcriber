# Third-party notices

This file records licenses and provenance for third-party portions used by the
optional GigaAM and Nemotron backends and their model artifacts. These notices apply to
to the corresponding third-party material; they do not relicense the
local-transcriber project as a whole.

## Giga Pisar source code

The modules in `local_transcriber/gigaam/` are adapted from
`server/giga_core.py` in Giga Pisar at commit
[`8e5e0bb77b5e63ff27e74a909ee7c7e24afe0fc0`](https://github.com/moznoazachem/giga-pisar/tree/8e5e0bb77b5e63ff27e74a909ee7c7e24afe0fc0).
The pinned source is licensed under the following terms:

```text
MIT License

Copyright (c) 2026 moznoazachem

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
```

## GigaAM v4 model artifact

The default `gigaam` installer downloads the community export
[`guest363/gigaam-v4-e2e-rnnt-int8-onnx`](https://huggingface.co/guest363/gigaam-v4-e2e-rnnt-int8-onnx/tree/b325c09e4b92368930db3f7ae9948fde45fa5572)
at revision `b325c09e4b92368930db3f7ae9948fde45fa5572`. The export was prepared
for Podtekst from the official [`ai-sage/GigaAM-v4` RNN-T weights](https://huggingface.co/ai-sage/GigaAM-v4/tree/rnnt),
retaining only the E2E head, with an INT8 encoder and FP32 advance graph.
This is a community ONNX conversion, not an official ONNX release. The model
files are downloaded separately and are not bundled with local-transcriber.
The export includes the [MIT license (Copyright © 2026 Giga)](https://huggingface.co/guest363/gigaam-v4-e2e-rnnt-int8-onnx/blob/b325c09e4b92368930db3f7ae9948fde45fa5572/LICENSE);
the [official RNN-T weights include the same MIT terms](https://huggingface.co/ai-sage/GigaAM-v4/blob/rnnt/LICENSE).

## GigaAM v3 model artifact

The supported `v3_e2e_rnnt` ONNX int8 bundle is a converted and quantized form
of the GigaAM v3 model created by the GigaChat Team. The upstream model and the
release bundle are licensed separately from the Giga Pisar source code.

Primary model source:
[`salute-developers/GigaAM`](https://github.com/salute-developers/GigaAM/tree/559d88d6b72541412743929f633a6ae7c9950b85).
The official repository identifies the `v3_e2e_rnnt` weights as
[`ai-sage/GigaAM-v3`, revision `e2e_rnnt`](https://huggingface.co/ai-sage/GigaAM-v3/tree/7655ad717f8122257385bb4b2f373db3697e8680).

Supported converted bundle:
[`gigaam-v3-onnx-int8.tar.gz`](https://github.com/moznoazachem/giga-pisar-cli/releases/download/v1.0/gigaam-v3-onnx-int8.tar.gz)
from Pisar CLI v1.0, GitHub asset ID `525206315`, SHA-256
`e5a75ab56ab6d3f3a70ab17dd1ce858fe8180597963839dc806014447483224c`.
The download URL and tag are not treated as immutable; the checksum identifies
the supported artifact.

The model is licensed under the following terms:

```text
MIT License

Copyright (c) 2024 GigaChat Team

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
```

No code from the `giga-pisar-cli` repository is copied into this project. Its
release is referenced only as the provenance of the pinned model artifact.

## Nemotron speaker diarization (optional)

`just install-nemotron` downloads NVIDIA's
[`Nemotron-3-Diarization.q8_0.gguf`](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/f667ed73aee57d40cc39428eb768b4fd87a0a29e/Nemotron-3-Diarization.q8_0.gguf)
from the pinned model revision and verifies SHA-256
`08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1`.
The model is distributed under the NVIDIA Open Model License (OpenMDW 1.1); see the linked model page for terms.
Review its terms before installation or redistribution.

The installer builds [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp)
from source revision `97a15afa5caa9bce5baaa86c1184103877af4101`, with its
pinned ggml submodule. Its source is Apache-2.0 and includes additional
third-party notices. This project does not redistribute the model or runtime.

## MLX Whisper and turbo alignment metadata

`benchmarks/prepare_mlx.py` adapts the parameter-name/layout mapping from
[Apple's MLX Whisper converter](https://github.com/ml-explore/mlx-examples/blob/796f5b53cab69a3d48a44233ce21aae889e94a08/whisper/convert.py).
`local_transcriber/whisper_mlx.py` includes the turbo alignment-head metadata from
[OpenAI Whisper v20250625](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py).
The MLX runtime and model weights are installed separately; they are not bundled
with this project. The managed installer promotes the pinned
[MLX community turbo checkpoint](https://huggingface.co/mlx-community/whisper-large-v3-turbo/tree/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb)
from F16 storage to F32. The corresponding source material uses these terms:

```text
MIT License

Copyright © 2023 Apple Inc.
Copyright (c) 2022 OpenAI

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
```
