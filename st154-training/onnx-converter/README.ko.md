# ST156 — 공식 수퍼토닉3 ONNX 가중치 변환기

[English](README.md) · [ST154 학습 설치법](../README.ko.md)

공식 ONNX 네 개에서 네이티브 PyTorch용 safetensors 다섯 개를 생성합니다. 외부 연구자의 변환 가중치를 내려받을 필요가 없습니다. 대응표에는 이름, 형상, 변환 규칙, SHA256 검증값만 있으며 모델의 실제 가중치 배열은 포함하지 않습니다.

## 사용법

[공식 Supertonic 3](https://huggingface.co/Supertone/supertonic-3)의 모델을 해당 이용조건에 따라 준비합니다. mapping.json에 기록된 공식 ONNX 파일 해시와 일치해야 합니다. 출력 폴더는 존재하지 않는 새 경로를 지정하세요.

```sh
python -m pip install -r requirements.txt
python convert_onnx.py convert --mapping mapping.json \
  --onnx /path/to/official/onnx --out /path/to/new/WEIGHTS
```

별도의 네이티브 구조 설치 및 학습 방법은 [ST154 설치법](../README.ko.md)을 참조합니다. 검증한 외부 신경망 구조는 [yentur/supertonic-v3-pytorch 커밋 477d01b](https://github.com/yentur/supertonic-v3-pytorch/tree/477d01b27cebfda933a97e61a39be365349aab24)이며, [chantysothy/supertonic-pytorch](https://github.com/chantysothy/supertonic-pytorch)를 기반으로 합니다. 외부 코드와 모델 가중치를 재배포하지 않습니다.

## 검증 결과 (2026-12-15)

| 파일 | 텐서 수 | 원소 수 |
|---|---:|---:|
| duration_predictor.safetensors | 98 | 864706 |
| text_encoder.safetensors | 147 | 9013760 |
| vector_estimator.safetensors | 358 | 64030048 |
| vocoder.safetensors | 104 | 25338419 |
| cfg_tokens.safetensors | 3 | 25856 |
| 합계 | 710 | 99272789 |

직접 복사·형상 변환 666개, 전치 44개. Initializer 709개, Constant 1개. 출력 파일 다섯 개가 기존 로컬 참조 파일과 바이트 단위로 동일했습니다. 공개용 대응표와 수정하지 않은 고정 커밋 외부 구조로 재구성한 별도 환경에서도 동일한 파일을 생성했습니다. 실제 M2/MPS ST154 사전 시험: prefix 오차 0.0, 복합 손실 0.6234882473945618, TTL 기울기 크기 28.354049682617188. 임베딩 갱신은 하지 않았습니다.

## 연구용 도구와 한계

audit_tensors.py는 적법하게 확보한 참조 가중치와 ONNX 내부 텐서를 해시로 비교합니다. make-map 명령은 그 결과에서 대응표를 만듭니다. 일반 변환에는 참조 가중치와 이 과정이 필요하지 않습니다. 임의의 ONNX 모델을 PyTorch로 변환하는 범용 컴파일러는 아니며 검증되지 않은 ONNX 판본은 거부합니다. 새 컴퓨터에서의 설치, 공개판 장기 학습 및 ONNX와 네이티브 기울기 동등성은 검증하지 않았습니다.

외부 구조 코드와 모델의 이용조건은 별도로 적용됩니다. 허락 없이 가중치를 재배포하지 마세요. [연구소 공개 정책](../../docs/policy.ko.md).
