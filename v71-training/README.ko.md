# V71 공유 TTL 학습기 — Supertonic 3
[English](README.md) · [연구소](../README.ko.md) · [ST100 문구](../st100-ko/README.ko.md)

V69/V71의 실제 연구 절차를 바탕으로 다시 구현한 독립 Python 명령줄 학습기입니다. 음성 합성 모델과 WavLM의 가중치는 고정하고, 한 화자의 여러 문구에서 하나의 TTL(1×50×256, 12,800개 값)만 Adam으로 최적화합니다. DP(1×8×16)는 시작 스타일 그대로 유지합니다. 공개된 ST100 문구와 사용자가 직접 준비한 권리 확보 음성만 사용합니다.

## 설치 및 준비

Python 3.13의 기존 연구 환경에서 확인했습니다. 독립 환경을 권장합니다. requirements는 해당 환경의 주요 버전을 기록한 것이며 모든 OS에서 새 설치를 검증한 것은 아닙니다. PyTorch와 torchvision은 운영체제/장치에 맞는 호환 빌드를 설치하세요.

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/v71-training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_train
```

별도로 [공식 Supertonic 3 모델](https://huggingface.co/Supertone/supertonic-3)과 [Microsoft WavLM-Large](https://huggingface.co/microsoft/wavlm-large)를 해당 이용 조건에 따라 확보합니다. 자동 다운로드는 하지 않습니다. 모델 폴더에는 Supertonic의 onnx/tts.json, unicode_indexer.json, 네 ONNX 모듈과 voice_styles/가 있어야 합니다. WavLM은 Transformers가 직접 읽을 수 있는 로컬 모델 디렉터리(config.json, 가중치 등)여야 합니다.

[ST100 원문](../st100-ko/)을 같은 화자·가능한 일정한 녹음 조건에서 발화한 참조 자료를 준비합니다. 오디오 폴더에 T001.wav부터 T100.wav까지 저장합니다. 녹음·합성·훈련·배포에 필요한 허락을 먼저 확보하고 특정인 사칭이나 기만에 사용하지 마세요.

## 빠른 실제 모델 점검

```sh
python train.py smoke --model /path/to/supertonic-3 --device cpu
```

공식 M1/M3에서 한 짧은 문구로 실제 ST3 순전파, 스펙트럼 손실, 역전파와 TTL 갱신을 확인합니다. WavLM을 사용하지 않는 단일 업데이트 점검입니다. 별도 음성 파일이나 새 임베딩은 저장하지 않습니다.

## 학습

```sh
python train.py train \
  --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large \
  --initial /path/to/supertonic-3/voice_styles/M1.json \
  --audio /path/to/authorized-wavs \
  --device mps --wavlm-device cpu \
  --steps 2000 --every 80 --out runs/voice01
```

Apple Silicon에서 MPS를 사용할 수 있지만 이번 공개판의 실제 모델 검증은 CPU에서 수행했습니다. CPU 또는 CUDA로 명시할 수 있으며, 다른 장치 및 MPS 장시간 안정성은 미검증입니다. 메모리 부족 시 먼저 CPU에서 짧은 시험을 실행하세요. 예: 위 명령에서 --device cpu --steps 1 --every 1. WavLM-Large는 큰 모델이라 전체 실행이 오래 걸리고 많은 메모리를 요구할 수 있습니다. --spectral-only는 WavLM이 없는 비교 실험이며 V71 복합 손실이 아닙니다.

## 학습 설정과 분할

| 설정 | 기본 |
|---|---|
| 최적화 대상 | 공유 TTL만, DP·모델 고정 |
| Adam 학습률 | 0.0002 |
| 손실 | WavLM hidden_states[4] 시간평균·표준편차 MSE + 0.25 × 스펙트럼 거리 |
| 스펙트럼 | RMS 정규화, 512·1024·2048 FFT, log magnitude의 평균/표준편차 모양 코사인 거리 |
| 학습/평가 NFE | 5 / 16 |
| 시드 | 1701 + 문구별 고정 시드 |
| 경사 클리핑 | 1.0 |
| 학습/선택/최종 평가 | T001–072 / T073–080 / T081–100 |

역사적 V71 래퍼에서는 선택 문구 중 T073·T080만 사용하는 실행도 확인되었습니다. 이 공개판은 T073–080 전체를 선택에 사용합니다. 체크포인트 간격, 초기 프리셋 직접 선택 및 CPU STFT 사용도 독립 구현상의 차이입니다. 과거 실행을 비트 단위로 복제하는 것이 아닙니다.

## 이어서 학습 및 검증

출력 폴더의 config.json에는 모델 및 학습/선택 음성의 해시와 설정이 기록됩니다. 각 step_00080 등 폴더의 style.json은 Supertonic 형식이며 selection.json에 선택 손실, state.pt에 Adam과 스케줄러 상태를 저장합니다. 자신이 만든 체크포인트만 사용하세요. 원본 스타일과 기존 출력 파일은 덮어쓰지 않습니다.

앞의 학습 명령에서 동일한 --out과 모든 설정을 유지하고 --resume runs/voice01/step_00080/state.pt 및 더 큰 --steps 값을 추가하면 이어집니다. 체크포인트 번호는 실제 생성한 것으로 바꾸세요. 출력 폴더는 처음 학습 전 존재하지 않아야 하며 상위 폴더는 자동으로 만들어집니다.

선택 손실과 개발 문구 청취만으로 최종 스타일을 결정한 후 아래처럼 평가합니다.

```sh
python train.py evaluate \
  --model /path/to/supertonic-3 --wavlm /path/to/wavlm-large \
  --audio /path/to/authorized-wavs --device cpu \
  --style runs/voice01/step_02000/style.json --out holdout_report.json
```

학습할 때와 같은 speed, seed, eval-nfe 및 objective를 지정하세요. 평가가 열어 보는 음성은 T081–100뿐입니다. 이 자료로 다시 체크포인트를 선택하거나 튜닝하지 마세요. 공개판은 수치 손실을 출력하며 자동 음성 유사도 성공이나 실제 청취 품질을 판정하지 않습니다. 독립 청취 및 추가 화자/문장 평가가 필요합니다.

## 확인한 검증 범위
2026-12-11 MacBook Air M2 16GB: 자동 단위 테스트 7개 통과(분할, 순서, 스펙트럼 경사, 통계 손실, 스타일 저장, 문구 스키마, Adam 이어학습). 실제 로컬 공식 ST3 ONNX를 PyTorch로 변환하여 CPU에서 단일 스펙트럼 손실 역전파와 TTL 갱신 성공(손실 0.107641, gradient norm 0.591862). 무작위 초기화한 소형 WavLM을 로컬에서 저장·불러와 4번째 층 통계 및 복합 손실의 역전파도 별도로 확인했습니다. 이는 사전학습 Large 모델이나 음색 품질 검증이 아닙니다. 실제 WavLM-Large 가중치가 로컬에서 확인되지 않아 복합 손실을 사용한 2,000스텝 전체 학습은 이번에 수행하지 않았습니다. 모델 변환과 공식 ORT의 수치 동등성 역시 별도 검증 과제입니다. onnx2torch의 인덱싱 deprecation 경고가 관찰되었습니다. V71의 기존 역사적 결과는 [연구 기록](../docs/v71.ko.md)을 보세요.

## 공개 범위
자체 구현과 테스트, 학습법만 공개합니다. 학습 음성, 개인 스타일/임베딩, 가중치, 체크포인트는 포함하지 않습니다. 변환 접근의 외부 출처와 MIT 고지는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 명시했습니다. 모델과 의존성은 각각 별도 라이선스를 따르며 저장소 자체 연구 코드의 기존 공개 정책은 변경하지 않습니다.
