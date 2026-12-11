# 수퍼토닉3 독립 연구 총람 — 2026년 8월~12월
[English](research-atlas.en.md) · [목차](../README.ko.md)

본 문서는 Apple Silicon M2에서 수행한 독립 연구의 계보를 정리한다. Supertone의 공식 연구가 아니다. 기존 내부 문헌과 2026-12-11 색인(실험 최상위 항목 884개, 숫자 접두어 200계열, 제한 깊이의 근거 문서/결과 1,253개)을 토대로 주제별로 재구성했다. 이 개수는 독립 실험 횟수나 성공 횟수가 아니다. 원본 전체를 재실행하지 않았다. 개인별 음성, 스타일 값, 학습 상태, 권리가 불명확한 원자료/수치 및 개인 식별자는 공개하지 않는다.

## 1. 연구 질문과 용어
공개 Supertonic 3의 모델을 고정하고 사용 가능한 스타일 조건을 이해·추정·제어할 수 있는가? 비공개 reference encoder를 정확히 재현하는 문제, 특정 음색에 가까운 기능적 스타일 찾기, 새로운 캐릭터의 음성 설계를 별개의 목표로 다룬다.
- TTL: [1,50,256], 12,800개 값의 음향 조건.
- DP: [1,8,16], 128개 값의 발화 시간 조건.
- V71/V14/V4-C는 내부 연구 기준선이며 공식 모델 버전명이 아니다.
- 스타일 좌표, 생성 음성의 화자 유사도, 사람의 청취 선호는 서로 다른 평가 대상이다.

## 2. 연대기
| 시기 | 연구 갈래 | 역사적 판정 |
|---|---|---|
| 8/7~9 | 구조·문헌·NANSY++ 계보, 역추정, attention/운율 | 구조 가설과 실험 기반 마련 |
| 8/8 | 정해진 5문장 특징 → 저랭크 TTL/DP 추정 → JSON → 합성 | 제어된 조건에서 구현 및 테스트; 미지 화자 일반화 미입증 |
| 8/12~17 | vocoder 활성, 시간 오류, gradient 역추적, 장기 TTL 최적화 | V71 청취 기준선 형성; DP 저랭크 복원은 제약 |
| 8/17~20 | V14 음역/음색 변화 방향, V17 후보 확대, Register | 청취 가능한 일부 축 확인; 큰 이동에서 잡음 |
| 8/20~23 | V72 다중 시작점, Blue/Qwen/Seed-VC/OpenVoice 비교 | 원본 좌표의 유일성 미입증; 외부 변환만으로 해결되지 않음 |
| 8/22~26 | latent filling, radius, leaveout, keep50, native inverse, K/V, sparse support | 대규모 탐색; 일반화 실패와 국소 민감도 단서 |
| 8/26~9/4 | 단일 WAV 기준선, V4-C 운율, PCA/잔차, 장문 | V4-C 비교 기준; 저차원화가 풍성함을 해칠 수 있음 |
| 9/3~11 | 노이즈 제거, 가속, 캐릭터 실시간 대화, KorvaTTS, 초파리 영감 희소 표현 | 비교 도구와 실패 기록 보존 |
| 9/20 | 중단 분기 및 캐시/중복 환경 정리 | 재현 가능한 기록 우선 보존 |
| 10월 | M2 PyTorch/MLX/Rust 비교, 음성 도구 실험 | 환경별 검증 필요 |
| 12/10~11 | 한영 지식 공개, ST01 근거 색인, ST02 공식 프리셋 재현성 | 새 합성 기준선 완료; 공간 탐색은 가설 단계 |

## 3. 연구 분야별 색인
| 분야 | 포함된 연구 | 배운 점 및 한계 |
|---|---|---|
| 구조 해부 | TTL/DP, NANSY++ 계보, text embedding, K/V, attention, CFG, VE trajectory, causal switch | 이전 released graph 분석에서 TTL은 Vector Estimator의 고정 Key에 대응하는 Value 경로로 들어갔다. 50개 슬롯 의미의 완전한 규명은 아님. |
| 초기 역추정 | 5문장 acoustic features, MFCC/F0/active span, ridge/PCA, token-wise SLERP teacher, feature runtime drift | 제어된 synthetic/preset 조건에서 복원 가능. 런타임 버전에 따라 특징이 달라짐. 실제 화자 일반화와 구별. |
| V71/V72 | 장기 TTL 최적화, 여러 문장, 다중 시작점, common-init geometry, holdout | V71은 내부 청취 기준. 동일 목표의 서로 다른 시작점이 같은 TTL 좌표로 수렴한다는 증거 부족. common-init만으로 일반화 해결 불가. |
| V14 | Register, speaker 방향, common delta, 성별 변화, basin, PC 축, zero control, 국소 탐색 | 일부 축 이동은 실제 청취 변화. 과도한 이동에서 잡음. 음향 특성의 독립성/보편성 미입증. |
| V4-C | 단일 WAV 기반 최적화, 교사 운율, 긴 문장 분할, V4D/E/F 비교 | 제한된 사례의 역추정 기준. 자연스러운 운율과 풍성한 음색은 동일 목표가 아님. |
| 잠재공간 | PCA·잔차, token ablation, keep50/leaveout, radius, latent filling, local Jacobian, off-span | 저차원 압축만으로 좋은 음색을 보장하지 못함. 무작위 이동과 출력 민감 방향 구분 필요. |
| 직접 역산 | V135 native CFM velocity, terminal latent shooting, trajectory, waveform fit | 손실 감소와 원래 좌표 복원이 일치하지 않음. 비단사성 자체의 수학적 증명은 아님. |
| 희소 방향 | V136 oracle projection, local support, pair/triple search, non-oracle coefficient | 일부 방향이 출력에 큰 영향. top-K singular value가 중요도 순서라는 가정 실패. oracle 보정은 실제 입력에서 얻을 수 없음. |
| 외부 특징 | WavLM, ECAPA, x-vector, BlueCodec, FACodec, Qwen, speaker verification | 화자 구별력이 높은 표현도 ST3 좌표계와 자동 정렬되지 않음. |
| 일반화 | V113~126 mapper/latent/temporal, V127~128 additive bridge, V130~132 reference K/V, V133~134 synthetic inverse | 제한 데이터/평가 조건에서 unseen transfer gate 실패. synthetic anchor 재사용은 화자 독립 검증이 아님. |
| 기타 후속 | V137~149 Blue/Qwen/latent locator, V150~181 axis/residual/gradient, V182~218 single-WAV·운율·seed, V220~222 trajectory | 연구 계열의 존재와 가설을 기록. 모든 세부 후보의 성패를 검증한 것은 아님. |
| 음성 품질 | F0, 스펙트럼, 공명, 발화 길이, RMS, pause, denoise, vocoder | 수치와 청취 불일치; equal-RMS 비교, 동일 문장/seed, 복수 평가 필요. |
| 생물학 영감 | 희소 무작위 확장, k-winner, pattern separation, perturbation | 제한된 paired style에서 분리 여유 증가; 누락/노이즈에 취약한 조건. 신경회로 재현이나 일반 성능 우위는 아님. |
| 실행 환경 | ONNX CPU, MPS/CPU 분리, MLX, Rust, Android 독서 | 모델/런타임/장치별 측정. 외부 포트 성적을 자체 M2 성적으로 혼동 금지. |

## 4. 실패에서 얻은 연구 규칙
1. 정확한 비공개 TTL 좌표의 역복원을 일반 음성 유사도와 동일시하지 않는다. 여러 초기값/목적함수가 서로 다른 해를 만들 수 있다.
2. 합성 앵커로 생성한 학습 데이터에서 동일 앵커를 다시 찾는 것과 새 화자 일반화는 다르다. 앵커를 분할하기 전에 보간 데이터를 생성하면 누설이 발생할 수 있다.
3. 화자 유사도 하나로 성공 선언하지 않는다. held-out 문장, 독립 평가기, 발음, 잡음, 음량 보정 청취가 필요하다.
4. 정답 latent에 접근하는 oracle 실험은 민감도 연구에는 유용하지만 실행 가능한 복원기의 성능은 아니다.
5. V113~126 exact mapping 및 V127~128 additive bridge의 중단 결정을 존중한다. V131/132에서도 K/V를 바꿀 수 있다는 것과 화자별 안정적 표현 생성은 별개였다. 새 증거 없이 step/rank/loss 변경만 반복하지 않는다.
6. V133의 synthetic inverse는 알려진 앵커 영역에서 의미가 있었지만 엄격한 leave-speaker-out에서 일반화가 입증되지 않았다. V135/V136의 민감도 단서는 유망하나 품질/전이 검증을 요구한다.
7. 과거 V14의 실제 청취 증거를 새로운 공간 탐색의 출발점으로 삼되, 조절축의 보편적 의미는 가정하지 않는다.

## 5. 새 연구 질문
2026-12-11 이후의 우선 과제는 기존 프리셋 단순 혼합이나 복제 반복이 아니라 음성 잠재공간의 탐색이다. 고정 모델의 출력에서 의미 있는 음향 특성이 어느 방향으로 어떻게 변하는지를 작은 섭동, 동일 norm의 대조군, 여러 문장/시드 및 별도 앵커에서 검증한다. 화자별 국소 축과 공통 축을 구분하고, 가능한 경우 품질-다양성 탐색으로 자연스러운 새 영역을 발견한다. 아직 이 방법의 성공을 입증하지 않았다. V71과 V4-C는 비교 기준으로 유지한다.

[ST02 공개 프리셋 실측](st02.ko.md) · [평가 및 공개 정책](policy.ko.md)

## 6. 참고 출처
- [Supertonic 3 모델](https://huggingface.co/Supertone/supertonic-3), [공식 코드 보관소](https://github.com/supertone-oss-archive/supertonic)
- [김경민 supertonic.embed](https://github.com/kdrkdrkdr/supertonic.embed) (외부 연구)
- [David Valin Rust 구현](https://github.com/DavidValin/supertonic3-tts), [ST3 voice clone](https://github.com/saurabhv749/supertonic3-voice-clone), [PyTorch 포트](https://github.com/chantysothy/supertonic-pytorch)
- [Embeddings Trainer](https://github.com/Saganaki22/supertonic_embeddings_trainer), [KorvaTTS](https://github.com/dogenthq/KorvaTTS)
외부 코드/가중치 재배포 없음. 이 링크는 연구 계보의 참고이며 자체 성과와 구별한다. 과거 내부 문헌은 비공개 보존한다. 본 총람은 역사적 재해석이며 모든 원 실험을 독립 재현한 논문이 아니다.
