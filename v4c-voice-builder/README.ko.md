# V4-C Voice Builder — 단일 WAV 기반 음성 연구 도구

[English](README.md) · [연구소](../README.ko.md) · [V4-C 역사적 연구](../docs/v4c.ko.md)

기존 V4-C Studio의 두 단계 연구를 독립 명령줄 도구로 정리했습니다. 한 개의 참조 WAV와 정확한 한국어 대본으로 시작합니다. 먼저 V3에서 화자 특성을 추정하고, V4-C에서는 공식 교사 스타일의 운율 형태를 참고하여 학습된 TTL을 제한된 범위에서 정제합니다. 수퍼토닉3 모델 및 DP는 고정합니다. 비공개 원본 인코더의 정확한 재현이나 완벽한 음성 복제를 뜻하지 않습니다.

## 설치

Python 3.13의 기존 Mac M2 환경에서 검증했습니다. 전체 저장소를 내려받아 옆 폴더의 V71 미분 가능 백엔드 및 ST100 문구를 함께 이용합니다. PyTorch·torchvision·torchaudio는 사용 장치에 맞는 호환 빌드를 설치하세요. 새 환경 설치와 모든 OS 조합을 검증한 것은 아닙니다.

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab/v4c-voice-builder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_builder
```

별도로 아래 모델을 이용 조건에 따라 확보합니다. 자동 다운로드와 TLS 인증 우회는 하지 않습니다.
- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3): onnx/ 및 voice_styles/가 있는 루트.
- [WavLM-Large](https://huggingface.co/microsoft/wavlm-large): 로컬 Transformers 모델 디렉터리.
- [WavLM-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv): 로컬 화자 검증 모델 디렉터리.

권리를 확보한 깨끗한 단일 화자 WAV(0.25~40초, 실제로는 몇 초 이상 권장)와 정확한 대본을 준비합니다. 다른 사람을 사칭하거나 기만하는 데 사용하지 마세요. 참조 음성은 모노·44.1kHz로 변환하고 양 끝의 낮은 음량 구간을 제거합니다. 녹음과 대본이 일치하지 않으면 같은 문장 손실의 의미가 달라집니다.

## 1. V3: 한 개 WAV에서 공유 TTL 추정

```sh
python builder.py fit \
  --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large \
  --speaker-model /path/to/wavlm-base-plus-sv \
  --initial /path/to/supertonic-3/voice_styles/M1.json \
  --wav reference.wav --text "참조 WAV의 실제 한국어 대본" \
  --device cpu --ssl-device cpu --steps 2000 --out v3.json
```

V71의 72/8/20과 **다른** 문구 분할입니다. ST100의 T001~T090을 사용하되 T081을 실제 참조 대본으로 대체합니다. 나머지 89개는 다른 문장으로 합성한 뒤 동일한 참조 음성의 화자 특징과 비교합니다. 별도 WAV 89개가 필요한 것은 아닙니다. T091~T100은 학습에 쓰지 않고 마지막에 동일 참조와의 화자 유사도를 보고합니다. 이것은 독립 화자 검증이나 미학습 문장의 대응 녹음과 비교하는 시험은 아닙니다.

각 Adam 단계에서:
- 다른 문장: WavLM-base-plus-sv 임베딩 코사인 거리.
- 정확한 참조 문장: WavLM-Large hidden_states[3]의 평균/표준편차 MSE + 0.15 × 시간 보간 프레임 Smooth L1 + 0.25 × 화자 코사인 거리.
- 두 경사를 누적하고 1.0으로 클리핑한 다음 TTL만 갱신.

기본 학습률 2e-4, NFE 6, speed 1.05, 2,000스텝. 처음에는 --steps 1 --nfe 1로 점검하세요. CPU 이외 장치는 실험적입니다. 이 구현은 V3 원형의 정확한 체크포인트 재개, 자동 초기 스타일 선택, 캐시 및 평가 대시보드를 포함하지 않습니다. 사용자가 초기 스타일을 선택하며 일정 간격으로 중간 스타일 JSON을 저장합니다. 기존 스타일에서 새 학습을 시작할 수 있지만 Adam 상태의 정확한 재개는 아닙니다.

## 2. V4-C: 교사 운율 정제

```sh
python builder.py refine \
  --model /path/to/supertonic-3 \
  --base v3.json --teacher /path/to/supertonic-3/voice_styles/M1.json \
  --wav reference.wav --text "참조 WAV의 실제 한국어 대본" \
  --device cpu --steps 100 --out final.json
```

기존 V4-C의 핵심을 보존했습니다.
- 공식 교사 스타일로 같은 문장을 seed 4901, 5002, 5103에서 합성하여 운율을 평균합니다.
- 교사의 F0·에너지 윤곽을 참조 음성의 변동 폭에 맞추고, 교사 90% + 참조 10%의 형태를 만듭니다. 끝부분 22%에는 참조를 60% 추가 반영합니다(앞 혼합 결과에 대한 추가 혼합).
- 두 학습 시드 4901/5103에서 미분 가능한 자기상관 기반 F0 대리지표, 1·2차 변화, 에너지, 문장 종결, 절대 음높이 중심·분산 및 시드 간 일관성을 최적화합니다.
- 원래 V3 TTL과의 MSE tether 가중치 60, 학습률 2e-5, 경사 클리핑 0.35, 전체 L2 변화량 상한 0.12, 개별 원소 변화량 상한 0.004. DP는 변경하지 않습니다.

교사 운율은 음성 합성의 자연스러움 개선을 목표로 한 실험적 대리지표입니다. 특정 화자의 실제 음성 생성 또는 자연스러움 개선이 보장되지 않으며, F0 검출 범위(65~350Hz)와 시간 보간 방식의 제약이 있습니다. 이 정제 단계는 WavLM 모델을 요구하지 않습니다.

## 3. 합성

```sh
python builder.py synthesize \
  --model /path/to/supertonic-3 --style final.json \
  --text "오늘도 좋은 하루 보내세요." --out sample.wav
```

공식 ONNX CPU 합성 경로로 로컬 WAV를 생성합니다. 동일한 문장과 시드에서 v3.json / final.json을 비교하고, 별도 문장에서도 자연스러움·발음·말끝·잡음·화자 일관성을 확인하세요. 원본 입력 파일 및 기존 출력 파일은 덮어쓰지 않습니다. 장문 분할은 이 공개 CLI의 범위 밖입니다.

## 검증

```sh
python builder.py smoke --model /path/to/supertonic-3 --device cpu
```

2026-12-11 MacBook Air M2: 자동 테스트 7개 통과(교사 혼합, 운율 경사, TTL L2/원소 제한, anchor 손실, 문구 분할, 무음 차단). 공식 M1/M3 프리셋만 사용한 실제 V4-C 단일 업데이트에서 손실 17.553346, 원시 경사 노름 129.401443, TTL 변화 L2 0.002263을 확인했습니다. 3개 교사 시드와 2개 학습 시드의 경로가 실행됐으며 제한을 충족했습니다. 이 손실은 품질 점수가 아니고 학습 전후 청취 성능을 입증하지 않습니다. onnx2torch 인덱싱 deprecation 경고가 있었습니다.

같은 날 실제 WavLM-Large 및 WavLM-base-plus-sv와 공식 ST3를 결합한 V3 단일 업데이트도 CPU에서 통과했습니다. 원시 경사 노름 3.877702, 손실 1.225525, TTL 변화 L2 0.022627이었습니다. 두 모델은 Studio에 보존된 로컬 자산으로 확인했으며 개인 음성은 쓰지 않았습니다. 아래 스크립트는 해당 시험 절차를 CLI로 정리한 것입니다(스크립트 자체의 별도 재실행은 하지 않음).

```sh
python smoke_v3.py --model /path/to/supertonic-3 \
  --wavlm /path/to/wavlm-large --speaker-model /path/to/wavlm-base-plus-sv
```

이 공개판은 과거 Studio의 전체 GUI, 장기 훈련 성능, 최적 프리셋 선택 및 정확한 재개를 재현한 것이 아닙니다. V3 2,000스텝 + V4-C 100스텝의 전체 새 학습과 독립 청취 검증은 수행하지 않았습니다.

## 공개 범위와 출처

학습 코드와 운율 분석 코드, 테스트 및 설명만 공개합니다. 개인 WAV·스타일·학습된 임베딩·가중치·체크포인트를 배포하지 않습니다. 원 Studio의 MIT 고지와 V71 외부 변환 코드의 출처는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 및 [V71 고지](../v71-training/THIRD_PARTY_NOTICES.md)에 기록했습니다. 모델과 패키지의 조건은 별도로 적용되며 기존 연구소 자체 코드 공개 정책을 변경하지 않습니다.
