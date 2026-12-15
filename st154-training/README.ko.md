# ST154 학습 소스 — 네이티브 PyTorch V71 복원

[English](README.md) · [연구 결과](../docs/st154.ko.md) · [기존 V71 공개 학습기](../v71-training/README.ko.md)

ST152–154에서 실제 사용한 공유 TTL 최적화 경로를 이식한 공개용 명령줄 도구입니다. 연구 코드는 공개하며 개인 음성, 학습된 스타일, 학습 상태, 모델 가중치는 포함하지 않습니다.

## 구성

| 파일 | 기능 |
|---|---|
| core.py | 스타일 JSON, 고정 잡음과 문장 순서, WavLM 4층, 복합 손실, 두 CFG 경로 전체 미분, MPS 메모리 관리 |
| train.py | 참조 특징 사전 계산, Adam, 학습률 스케줄러, 평가, 체크포인트, 이어학습 |
| prepare_manifest.py | ST100 문구와 로컬 WAV를 대응하는 자료 목록 |
| synthesize.py | 공식 ONNX로 한국어 음성 생성 및 청취 음량 조정 |
| test_core.py | 스타일, 순서, 잡음, 스펙트럼, 리샘플링, CFG 기울기 시험 |
| requirements.txt | 실제 사용 환경의 패키지 버전 |

## 중요한 외부 의존성

네이티브 구조는 [yentur/supertonic-v3-pytorch](https://github.com/yentur/supertonic-v3-pytorch)와 [chantysothy/supertonic-pytorch](https://github.com/chantysothy/supertonic-pytorch)에 기반합니다. **ST156 자체 변환기**로 공식 ONNX에서 호환 가중치 5개를 직접 생성할 수 있습니다. 외부 변환 가중치 다운로드는 필요하지 않습니다. [변환기 설명서](onnx-converter/README.ko.md).

별도 native-root 디렉터리 구조:

```text
native-root/
  supertonic_v3.py
  models_base.py
  assets/
    unicode_processor.py
    unicode_indexer.json
    tts.json
    ...
  WEIGHTS/
    duration_predictor.safetensors
    text_encoder.safetensors
    vector_estimator.safetensors
    vocoder.safetensors
    cfg_tokens.safetensors
```

[공식 Supertonic 3](https://huggingface.co/Supertone/supertonic-3)의 ONNX 모듈 네 개와 unicode_indexer.json, 공식 M1 스타일 및 [WavLM-Large](https://huggingface.co/microsoft/wavlm-large)를 별도로 준비합니다. 각 모델의 이용조건을 따르세요. 외부 모델 코드 자체는 복사하여 배포하지 않았습니다. 업스트림의 출처·권리 고지를 유지하고, 원본 가중치를 임의 재배포하지 마세요.

## 설치와 실행

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/st154-training
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_core
```

버전은 기존 M2 환경에서 확인된 값입니다. 플랫폼별 휠 또는 버전 접근성은 다를 수 있고 새 환경 설치는 검증하지 않았습니다. Python 3.11.7 환경에서 시험했습니다.

## 공식 ONNX에서 가중치 만들기

다음은 ST154 학습 폴더에서 실행합니다. 모든 출력 경로는 새 경로이며 ONNX 경로는 실제 경로로 바꾸세요. 검증한 외부 커밋을 사용합니다.

 ```sh
git clone https://github.com/yentur/supertonic-v3-pytorch.git native-upstream
git -C native-upstream checkout --detach 477d01b27cebfda933a97e61a39be365349aab24
mkdir native-root
cp native-upstream/supertonic_v3.py native-upstream/models_base.py native-root/
cp -R native-upstream/assets native-root/
python -m pip install -r onnx-converter/requirements.txt
python onnx-converter/convert_onnx.py convert \
  --mapping onnx-converter/mapping.json \
  --onnx /path/to/supertonic-3/onnx --out native-root/WEIGHTS
```

공식 ONNX 판본의 SHA256을 검사합니다. 불일치 시 변환이 중단됩니다. 이 구조와 변환 가중치로 실제 MPS 역전파까지 통과했습니다. 아래 NATIVE 경로는 생성한 native-root로 지정합니다.

권리를 확보한 단일 화자의 ST100 문장과 정확히 대응하는 모노 44.1 kHz WAV 100개(T001.wav–T100.wav)를 준비합니다. 아래 경로는 각자 실제 경로로 바꿉니다. 자료 목록에는 로컬 경로와 해시가 있으므로 공개하지 마세요.

```sh
python prepare_manifest.py --wav-dir /path/to/authorized-wavs --out manifest.json
export NATIVE=/path/to/native-root
export ONNX=/path/to/supertonic-3/onnx
export WAVLM=/path/to/wavlm-large
export INITIAL=/path/to/supertonic-3/voice_styles/M1.json
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/preflight --preflight-only
```

사전 시험은 실제 음성 합성과 역전파만 실행하며 임베딩을 갱신하지 않습니다. 통과하면 장기 학습을 시작합니다.

```sh
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/st154 --until 200
# 200에서 600 또는 2000으로 확장: 같은 입력, 코드, 환경, 출력 폴더
python train.py --manifest manifest.json --native-root "$NATIVE" \
  --onnx-dir "$ONNX" --wavlm "$WAVLM" --initial "$INITIAL" \
  --out runs/st154 --until 2000 --resume
```

기본 MPS. --device cpu 옵션이 있으나 CPU 장기 실행은 검증하지 않았습니다. 72개 문장 학습, 개발 문장 T073/T074 평가. T081–T100은 학습·선택에서 제외합니다. 학습 NFE 5, 평가 NFE 16, 초기 LR 0.0002, clipping 1, 시드 1701, DP 및 모델 가중치 고정. 10스텝마다 복구 상태, 200스텝 및 지정 종료 지점에서 평가·스타일 JSON을 저장합니다. 프로토콜이 바뀌면 이어학습을 거부합니다. 공개판의 프로토콜 형식은 기존 비공개 실험과 다르므로 옛 resume.pt를 그대로 읽을 수 없습니다.

```sh
python synthesize.py --native-root "$NATIVE" --onnx-dir "$ONNX" \
  --style runs/st154/checkpoints/step_1400/style.json \
  --text "오늘은 새로운 이야기를 시작합니다." --out example.wav
```

공식 ONNX CPU 합성은 네이티브 가중치 없이도 실행할 수 있으나 native-root/assets/unicode_processor.py가 필요합니다. 16 NFE, 44.1 kHz, 기본 프롬프트 번호 73에 대응하는 고정 시드, 선형 음량 조정. --raw는 원본 float WAV를 저장합니다. 실제 음색은 반드시 여러 문장과 청취로 검증하세요.

## 검증 범위

- 공개용 코드 문법 검사 통과.
- 단위 시험 6개 통과.
- 공개용 코드의 실제 M2/MPS 단일 사전 시험 통과: WavLM prefix 상대 오차 0.0, 복합 손실 0.6234882474, TTL gradient norm 28.35404968.
- 이전 비공개 연구 코드의 2,000스텝 실험은 완료했지만 공개용 이식 코드 자체의 2,000스텝 재실행 및 이어학습 실험은 아직 하지 않았습니다.
- 새로운 설치 환경, 모든 플랫폼, CPU/MPS gradient parity 및 보편 화자 성능은 검증하지 않았습니다. 6 GiB는 캐시 정리 기준이지 실제 메모리 상한이 아닙니다.

원본 프로젝트와 모델의 라이선스·이용조건은 별도 적용됩니다. 본 연구의 기존 [공개 정책](../docs/policy.ko.md)을 유지하며 새 포괄적 라이선스를 부여하지 않습니다. 권리를 확보한 자료만 사용하고 사칭, 인증 우회, 기만에 사용하지 마세요.
