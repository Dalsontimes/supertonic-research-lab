# 수퍼토닉 음성 합성 연구소
[English](README.md)

로컬 음성 합성, 음성 표현 및 재현 가능한 평가를 위한 독립 연구 기록입니다. 2026년 8월 Apple Silicon 환경에서 시작했습니다. Supertone 공식 프로젝트가 아닙니다.

## 연구 총람 갱신 — 2026-12-11

[전체 연구 총람](docs/research-atlas.ko.md) · [English research atlas](docs/research-atlas.en.md)

2026년 8~12월 연구 연대기, 구조 분석, 음성 임베딩 역추정, V71·V14·V4-C, 잠재공간 연구, 실패와 일반화 한계까지 정리했습니다. 실험 최상위 항목 884개, 검증 숫자 계열 200종, 제한 깊이 근거 파일 1,253개의 색인을 바탕으로 하며, 이 수치는 독립 실험이나 성공의 횟수가 아닙니다.

[ST02 — 공식 프리셋 실제 측정](docs/st02.ko.md) · [English benchmark](docs/st02.en.md): 28개 유한·비무음 합성, 관찰된 클리핑 0개, 시험 환경에서 동일 조건 파형 재현. 청취 및 미지 화자 성능은 검증하지 않았습니다.

## 연구 서재
| 연구 주제 | 한국어 | English |
|---|---|---|
| 합성 구조와 음성 표현 | [읽기](docs/architecture.ko.md) | [Read](docs/architecture.en.md) |
| 실험 결과와 한계 | [읽기](docs/findings.ko.md) | [Read](docs/findings.en.md) |
| Apple Silicon과 재현성 | [읽기](docs/reproducibility.ko.md) | [Read](docs/reproducibility.en.md) |
| 연구 윤리·자료·출처 | [읽기](docs/policy.ko.md) | [Read](docs/policy.en.md) |

## 핵심 연구 기준선
| 기준선 | 한국어 | English |
|---|---|---|
| V71 — 음색 품질 평가 | [읽기](docs/v71.ko.md) | [Read](docs/v71.en.md) |
| V14 — 음성 특성 조절축 | [읽기](docs/v14.ko.md) | [Read](docs/v14.en.md) |
| V4-C — 음색과 운율 | [읽기](docs/v4c.ko.md) | [Read](docs/v4c.en.md) |
## 실행 가능한 연구 예제
[한국어 안내](docs/examples.ko.md) · [English guide](docs/examples.en.md)

수치 실습 3종은 Python 표준 라이브러리만 사용합니다.

## 기존 연구 분석 모듈
Voice Lab의 기존 [분석 코드](backend/analysis/)에서 음향 지표, TTL·DP 분산 분해, 문장부호 휴지 분석, 실험 통계 집계 및 기존 테스트를 선별했습니다. Python 3.11 이상, NumPy, librosa, SoundFile, 테스트용 pytest가 필요합니다. 음성 녹음, 모델 가중치, 화자 임베딩은 포함하지 않습니다.
과거 연구의 방법론적 요약이며 음성 프리셋이나 학습 모델은 제공하지 않습니다.
음성 파일, 개인별 스타일, 임베딩, 학습 가중치, 외부 소스는 배포하지 않습니다. 과거 제어 실험은 처음 보는 실제 화자의 정확한 복원을 입증하지 않습니다. 기존 역사적 연구는 이번 공개를 위해 재실행하지 않았습니다. ST02는 공식 프리셋으로 새로 실행했으며 신규 학습은 하지 않았습니다.

공식 자료: [모델 카드](https://huggingface.co/Supertone/supertonic-3) · [공식 소스 보관소](https://github.com/supertone-oss-archive/supertonic).

자체 문서와 선별한 연구 소스는 공개 열람용이며 소유자가 별도 이용 허락을 선택하기 전 추가 재이용 허락을 부여하지 않습니다. 외부 라이선스는 별도로 적용됩니다.
