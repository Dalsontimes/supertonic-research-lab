# 수퍼토닉 음성 합성 연구소

**Supertonic 3에서 나만의 음성 스타일을 만들고, 음색과 운율을 연구하는 로컬 도구 모음입니다.**

[English](README.md) · [도구 선택](#내게-맞는-도구-고르기) · [연구 발견](#무엇을-발견했는가) · [연구 서재](#연구-서재)

2026년 8월 Apple Silicon에서 시작한 독립 음성 합성 연구입니다. Supertone 공식 프로젝트가 아닙니다.

연구 코드, 한국어 연구 문구, 성공·실패 기록을 공개합니다. 음성 녹음이나 스타일 JSON은 사용자가 권리를 확보해 준비하고, 모델은 별도로 받아야 합니다. 완성된 개인 음성, 학습축, 임베딩 및 모델 가중치는 제공하지 않습니다.

## 최신 연구 — ST154 (2026-12-15)

**[ST154 학습 소스 및 설치 설명서](st154-training/README.ko.md)** · M2/MPS 실모델 사전 시험 통과, 단위 시험 6개. [ST156 ONNX 가중치 변환기](st154-training/onnx-converter/README.ko.md) 공개 — 공식 ONNX에서 가중치 직접 생성.

[V71 네이티브 PyTorch 복원 연구](docs/st154.ko.md) · [English](docs/st154.en.md). 공유 TTL 목적함수를 유지한 네이티브 PyTorch/MPS 경로에서 2,000회 로컬 업데이트와 공식 ONNX 청취 시험을 완료했습니다. 두 개발 문장의 평균 최저 손실은 1400스텝 0.111864(초기 대비 84.22% 감소)입니다. The training source is also published separately; 미사용 자료·다화자 평가와 엄격한 기울기 동등성은 검증되지 않았습니다.

## 내게 맞는 도구 고르기

| 하고 싶은 일 | 준비물 | 이용할 도구 |
|---|---|---|
| **WAV 한 개**로 음성 스타일 만들기 | 녹음 1개와 정확한 한국어 대본, ST3·WavLM 모델 | [V4-C 음성 학습기 →](v4c-voice-builder/README.ko.md) |
| **여러 녹음**으로 음색 최적화 | ST100에 대응하는 WAV 100개, ST3·WavLM-Large | [V71 공유 TTL 학습기 →](v71-training/README.ko.md) |
| **기존 스타일 JSON**의 특성 바꾸기 | 직접 만든 방향 데이터 또는 대비 스타일 쌍 | [V14 조절축 도구 →](v14-axis-toolkit/README.ko.md) |
| **한국어 연구 문구** 준비하기 | 별도 준비물 없음 | [ST100-KO →](st100-ko/README.ko.md) |

세 프로그램은 수퍼토닉3 형식의 스타일 JSON을 만들거나 수정합니다. 학습기는 전체 음성 모델이 아니라 스타일 값만 최적화합니다. 명령줄 기반 연구 도구이며 설치 즉시 쓸 수 있는 음성 복제 앱은 아닙니다.

## 전체 사용 흐름

![단일 WAV는 V3와 V4-C, ST100 녹음은 V71로 학습하고 스타일 JSON을 V14로 선택적으로 조절하여 음성 합성](docs/figures/tool-workflow.ko.svg)

## 빠르게 시작하기

저장소 전체를 내려받습니다.

```sh
git clone https://github.com/Dalsontimes/supertonic-research-lab.git
cd supertonic-research-lab
```

**이미 스타일 JSON이 있다면 V14부터 시작하세요.** Python 3.10 이상에서 JSON 작업은 표준 라이브러리만 있으면 됩니다. 모델 다운로드도 필요하지 않습니다.

```sh
cd v14-axis-toolkit
python3 axis_tool.py --help
python3 -m unittest -v test_axis_tool
```

권리가 있는 대비 스타일 쌍으로 방향을 만들고 기존 스타일에 작은 변화를 적용합니다.

```sh
python3 axis_tool.py build --pair low.json high.json --out axis.json
python3 axis_tool.py apply --base base.json --axis axis.json 0.1 --out new_voice.json
```

예시의 입력 JSON 세 개는 사용자가 준비해야 합니다. 두 스타일의 차이가 자동으로 음역이나 음색의 의미축이 되는 것은 아닙니다. [V14 상세 사용법](v14-axis-toolkit/README.ko.md).

**참조 녹음에서 학습하고 싶다면** 별도 Python 환경과 [공식 Supertonic 3 모델](https://huggingface.co/Supertone/supertonic-3), 해당 WavLM 모델을 준비하세요. 처음에는 각 설명서의 CPU 단일 업데이트 점검을 실행한 뒤 장기 학습을 시작하는 것이 좋습니다.

- [단일 WAV 설치 및 학습(V4-C)](v4c-voice-builder/README.ko.md)
- [다중 WAV 설치 및 학습(V71)](v71-training/README.ko.md)

## 네 가지 공개 연구 도구

### 1. V4-C — 녹음 한 개로 학습하고 운율 정제

V3는 여러 한국어 문장의 화자 특징과 참조 녹음의 정확한 대본에서 얻은 음향 특징을 이용해 공유 TTL을 추정합니다. V4-C는 공식 교사 스타일을 세 시드에서 합성한 뒤 음높이와 에너지의 흐름을 참조해 원래 TTL에서 제한적으로 이동합니다. 발화 시간 조건(DP)은 그대로 둡니다.

- **입력:** 권리를 확보한 WAV 하나, 정확한 대본, 초기 스타일과 교사 스타일.
- **출력:** V3 및 정제된 스타일 JSON, 로컬 WAV 합성 명령.
- **검증:** 자동 테스트 7개 및 M2 CPU 실제 V3·V4-C 단일 갱신 통과. 장기 전체 학습과 독립 청취 품질은 미검증이며 정확한 학습 재개는 이번 판에서 제외했습니다.

[사용 설명서](v4c-voice-builder/README.ko.md) · [기존 연구](docs/v4c.ko.md) · [English](v4c-voice-builder/README.md)

### 2. V71 — 여러 녹음으로 음색 최적화

문구별 참조 음성을 이용해 하나의 공유 TTL을 학습합니다. WavLM-Large 4번째 층의 시간 통계와 여러 해상도의 스펙트럼 손실을 함께 사용합니다. DP와 모델은 고정합니다. 체크포인트 저장, 이어학습 및 최종 검증 명령을 제공합니다.

- **입력:** ST100 문구에 대응하는 T001.wav~T100.wav와 초기 스타일.
- **출력:** 스타일 JSON, 로컬 학습 상태, 개발·최종 검증 수치.
- **검증:** 자동 테스트 7개, 실제 ST3 스펙트럼 단일 갱신 및 별도 소형 무작위 WavLM 복합 손실 역전파 통과. 사전학습 WavLM-Large를 이용한 V71 전체 재학습은 미검증입니다.

[사용 설명서](v71-training/README.ko.md) · [기존 연구](docs/v71.ko.md) · [English](v71-training/README.md)

### 3. V14 — 음성 임베딩 공간 탐색

스타일 쌍에서 대비 방향을 만들거나 자체 NPZ 축을 불러와 TTL·DP를 양방향으로 움직입니다. 토큰을 재정규화하지 않으며 조절값 0에서 원본 텐서 값을 유지합니다. 원본 파일을 덮어쓰지 않습니다.

- **입력:** 기존 스타일 JSON과 직접 준비한 방향 또는 스타일 쌍.
- **출력:** 수정한 스타일 JSON.
- **검증:** 자동 테스트 11개와 공식 프리셋 구조 점검 통과. 기존 학습축은 포함하지 않으며 자동 의미축 발견이나 새로운 청취 검증을 제공하지 않습니다.

[사용 설명서](v14-axis-toolkit/README.ko.md) · [기존 연구](docs/v14.ko.md) · [English](v14-axis-toolkit/README.md)

### 4. ST100-KO — 한국어 연구 문구 100개

한국어 발성, 조음, 억양, 말투와 여러 발화 조건을 살피기 위한 원문 100개를 ID와 함께 보존했습니다. V71은 72개 최적화 / 8개 체크포인트 선택 / 20개 최종 검증으로 나눕니다. V3는 T081을 실제 대본으로 대체하고 별도의 90/10 문장 분할을 사용합니다.

[문구 설명서](st100-ko/README.ko.md) · [복원·개발 문구 80개](st100-ko/train.tsv) · [최종 검증 문구 20개](st100-ko/holdout.tsv) · [English](st100-ko/README.md)

## 음성 스타일 JSON이란?

| 구성 | 크기 | 역할 |
|---|---|---|
| TTL | 1 × 50 × 256 (12,800개 값) | 합성기의 음향 조건 |
| DP | 1 × 8 × 16 (128개 값) | 발화 시간 조건 |

공개 도구는 음성 생성기의 가중치를 고정한 상태로 이러한 조건을 다룹니다. TTL은 모든 차원의 음향 의미가 알려진 단순한 화자 벡터가 아닙니다.

## 무엇을 발견했는가

![핵심 발견 6가지와 연구 결론 3가지 — 연구 모식도](docs/figures/research-overview.ko.svg)

| 연구 | 과거 발견 | 한계 |
|---|---|---|
| V132 | TTL은 Vector Estimator의 고정 Key에 대응하는 Value 경로에 들어간다. | 슬롯별 의미 미확정. |
| V72 | 다른 시작점에서 동일 좌표로 수렴하지 않아도 화자 유사도가 개선될 수 있다. | 다중 해 가능성, 수학적 증명 아님. |
| V135 | 기존 화자 공간 밖의 일부 국소 방향이 무작위 방향보다 민감했다. | 보편 조절축 미입증. |
| V136 / PCA | 작은 잔차 성분도 음색에 중요할 수 있다. | 오라클·청취 관찰, 실용 복원 미해결. |
| V14 | 일부 Register·Speaker 방향에서 실제 음성 변화가 들렸다. | 독립 제어와 전이 미확정. |
| V113–133 | 화자 인식 표현과 합성 좌표가 자동 정렬되지 않았다. | 제한된 미지 화자 검증 실패. |

**연구 방향:** 비공개 인코더의 정확한 좌표 복원보다 기능적 음성 품질을 평가합니다. 단순 혼합 반복보다 잠재공간의 구조와 민감도를 연구하며, 보편축을 주장하기 전에 국소 조절 방향을 검증합니다.

과거 연구 결과와 가설을 종합한 것이며 새 실험 여섯 건을 재현했다는 뜻은 아닙니다. 자세한 근거와 실패 기록은 [전체 연구 총람](docs/research-atlas.ko.md)을 참고하세요.

## 검증 현황 한눈에 보기

| 연구 도구 | M2에서 확인한 것 | 아직 확인하지 못한 것 |
|---|---|---|
| V4-C | 단위 테스트 7개, 실제 V3·V4-C 단일 갱신 | 전체 2,000+100스텝 재학습, 청취 품질 |
| V71 | 단위 테스트 7개, ST3 스펙트럼 갱신, 소형 WavLM 경사 | 사전학습 복합 손실 전체 재학습 |
| V14 | 단위 테스트 11개, 공식 프리셋 구조 | 보편적 조절축, 새 청취 평가 |
| ST100-KO | 보존된 두 자료에서 원문 100개 일치 | 음소 균형 및 대표성 |
| [ST02](docs/st02.ko.md) | 28개 유한·비무음 합성, 클리핑 0, 동일 조건 재현 | 자연스러움·미지 화자 복원 |

테스트 수는 각 단위 테스트 묶음의 결과이며 전체 음질 보증을 뜻하지 않습니다. 기존 Mac 환경의 CPU 시험이며 새 환경 설치 및 MPS/CUDA·운영체제별 전체 동작을 인증한 것은 아닙니다.

## 연구 서재

2026년 8~12월의 연구 계보를 정리했습니다. 실험 최상위 항목 884개, 숫자 검증 계열 200종, 제한 깊이 근거 파일 1,253개를 색인했습니다. 독립 실험 횟수나 성공 횟수로 해석하면 안 됩니다.

| 연구 주제 | 한국어 | English |
|---|---|---|
| 전체 연구 총람 | [읽기](docs/research-atlas.ko.md) | [Read](docs/research-atlas.en.md) |
| 합성 구조와 음성 표현 | [읽기](docs/architecture.ko.md) | [Read](docs/architecture.en.md) |
| 발견과 실패 연구 | [읽기](docs/findings.ko.md) | [Read](docs/findings.en.md) |
| Apple Silicon과 재현성 | [읽기](docs/reproducibility.ko.md) | [Read](docs/reproducibility.en.md) |
| ST02 공식 프리셋 기준선 | [읽기](docs/st02.ko.md) | [Read](docs/st02.en.md) |
| 수치 연구 예제 | [읽기](docs/examples.ko.md) | [Read](docs/examples.en.md) |
| 연구 윤리·자료·출처 | [읽기](docs/policy.ko.md) | [Read](docs/policy.en.md) |

기존 [연구 분석 코드](backend/analysis/)에는 음향 지표, TTL·DP 분산 분석, 문장부호 휴지 분석, 실험 통계 집계 도구도 포함되어 있습니다.

## 저작권과 책임 있는 이용

권리를 확보한 음성·스타일만 사용하고, 사칭·인증 우회·기만적 합성에 이용하지 마세요. 개인 음성 및 스타일, 학습축, 체크포인트, 가중치는 공개하지 않습니다.

자체 연구 기여분은 공개 열람용이며 새로운 포괄적 재이용 라이선스를 부여하지 않았습니다. 출처가 명시된 MIT 기반 코드에는 해당 고지가 별도로 적용됩니다([V71](v71-training/THIRD_PARTY_NOTICES.md), [V4-C](v4c-voice-builder/THIRD_PARTY_NOTICES.md)). 모델과 의존성의 이용 조건은 각각 따릅니다. [공개 정책](docs/policy.ko.md).

외부 연구 및 공식 출처: [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) · [공식 코드 보관소](https://github.com/supertone-oss-archive/supertonic) · [supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed) · [Embeddings Trainer](https://github.com/Saganaki22/supertonic_embeddings_trainer).
