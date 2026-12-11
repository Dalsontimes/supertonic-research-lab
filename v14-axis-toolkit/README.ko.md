# V14 음성 조절축 도구
[English](README.md) · [연구소](../README.ko.md)

기존 V14의 exact-base raw-axis 적용 방식을 독립 명령줄 도구로 정리했습니다. 기준 스타일에 방향별 보정 크기와 조절값을 곱한 변화를 더합니다. 토큰 재정규화나 DP 재구성 없이, 조절값 0에서는 원래 텐서 값을 유지합니다. 개인 음성, 학습 임베딩, 실제 V14 학습축, 외부 basis 및 모델 가중치는 제공하지 않습니다. 원래 Register 축 자체 또는 단일 WAV 인코더를 공개하는 것이 아니라 기존 V14 방법의 독립 구현입니다.

## 시작하기
Python 3.10 이상. JSON 축 제작·적용은 표준 라이브러리만 필요합니다. NPZ 불러오기만 선택적으로 NumPy가 필요합니다.

저장소 루트에서:
```sh
cd v14-axis-toolkit
python3 axis_tool.py --help
python3 -m unittest -v test_axis_tool
```

### 1. 조절축 만들기
사용 권한이 있는 두 스타일 JSON을 준비합니다. 가능하면 동일 화자의 원하는 음향 특성만 다르게 한 낮은/높은 쌍을 이용합니다. 다음 파일명은 사용자 준비 자료의 예시이며 저장소에 포함하지 않습니다.

```sh
python3 axis_tool.py build --pair low.json high.json --part ttl --out local_axis.json
```
여러 쌍을 `--pair LOW HIGH`로 추가하면 부호가 정렬된 차이의 평균을 계산합니다. 서로 다른 임의 화자의 차이가 자동으로 음역·음색·감정의 의미축이 되는 것은 아닙니다. 청취와 독립 검증이 필요합니다.

### 2. 축 이동 및 저장
```sh
python3 axis_tool.py apply --base base.json --axis local_axis.json 0.1 --out voice_plus.json
python3 axis_tool.py apply --base base.json --axis local_axis.json -0.1 --out voice_minus.json
python3 axis_tool.py apply --base base.json --axis local_axis.json 0 --out voice_control.json
```
`--axis 파일 조절값`을 반복해 여러 축을 적용할 수 있습니다. TTL 1×50×256, DP 1×8×16 JSON을 출력합니다. TTL만 바꾸면 DP는 그대로 유지합니다. DP 축은 `--part dp`로 별도 제작합니다. 원본 파일을 덮어쓰지 않고 개인정보·로컬 경로가 담길 수 있는 부가 메타데이터는 제외합니다. 0에서 텐서 값은 유지하지만 JSON 문서 자체의 바이트까지 동일하다는 뜻은 아닙니다.

텐서별 합산 변화량의 상대 L2 노름을 기본 0.10으로 제한합니다. 이는 수치상 보수적인 제한일 뿐 음향 품질 보장이 아닙니다. 거부되면 조절값을 줄이세요. 숙련된 연구자는 `--max-relative-step`을 직접 지정할 수 있습니다.

### 3. 보유한 V14 형식 NPZ 축 불러오기
NumPy가 필요합니다. 아래는 권리를 확보한 자체 NPZ에 해당 키가 존재하는 경우의 예입니다.

```sh
python3 axis_tool.py import-npz --npz own_axes.npz --part ttl --direction-key axis_pitch_level --scale-key axis_pitch_level_projection_std --out local_register.json
```
NPZ는 제공하지 않습니다. pickle 로딩은 금지하며, 이미 크기가 반영된 방향은 scale 키를 생략할 수 있습니다.

### 4. 로컬 수퍼토닉3에서 청취
공식 모델은 별도 확보하고 모델 라이선스를 따릅니다.

```python
import numpy as np
from supertonic import TTS
tts = TTS(model="supertonic-3", model_dir="YOUR_MODEL_DIRECTORY",
          auto_download=False)
style = tts.get_voice_style_from_path("voice_plus.json")
np.random.seed(42)
wav, _ = tts.synthesize("안녕하세요. 오늘도 좋은 하루 보내세요.",
                        voice_style=style, total_steps=8, speed=1.0, lang="ko")
tts.save_audio(wav, "local_preview.wav")
```
같은 문장·시드에서 음수/0/양수를 비교한 뒤 별도 문장·시드에서 검증합니다. 음량을 맞춘 청취, 발음, 잡음 및 화자성의 변화를 살펴야 합니다. 권리 없는 합성 음성이나 파생축을 배포하지 않습니다.

## 검증 범위
2026-12-11 MacBook Air M2에서 자동 테스트 11개 통과. 공식 기본 프리셋 구조, 0 조절, 인공 NPZ 불러오기, TTL 변경 및 DP 유지에 대한 추가 점검 통과. 이번 도구 공개를 위한 새 합성·청취는 하지 않았습니다. 합성 예제는 기존 검증된 공식 API를 사용하지만 예제 자체를 재실행하지 않았습니다. 과거 청취 결과는 [V14 연구 문서](../docs/v14.ko.md), [연구 총람](../docs/research-atlas.ko.md)을 참고하세요. 좌표상 직교가 청취상 독립 제어를 보장하지 않습니다. 자동 축 발견기, 의미 보정된 슬라이더, GUI 및 모델 학습은 포함하지 않습니다.

기존 저장소 공개 정책에 따라 자체 연구 코드를 공개 열람할 수 있게 했으며, 이번에 별도의 재이용 라이선스를 새로 부여하지 않았습니다. [자료·저작권 정책](../docs/policy.ko.md).
