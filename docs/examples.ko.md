# 목소리 없는 연구 예제
[English](examples.en.md) · [목차](../README.ko.md)

Python 3.10 이상, 표준 라이브러리만 사용한다. 인터넷, 음성 파일, 모델, GPU가 필요 없다. 기존 연구 코드의 복사본이 아니라 연구 질문을 설명하기 위해 새로 작성한 독립 수치 예제다.

저장소 루트에서 실행:

```sh
python3 examples/research_baselines.py all
python3 examples/research_baselines.py v71
python3 examples/research_baselines.py v14
python3 examples/research_baselines.py v4c
python3 -m unittest discover -s tests -p test_research_baselines.py -v
```

| 예제 | 관찰할 점 |
|---|---|
| V71 | 두 행의 방향이 같아 행별 코사인 평균은 1이어도 크기 비율 차이 때문에 전체 코사인은 1보다 낮다. |
| V14 | 임의 2차원 벡터에 조절값을 적용한다. 0에서는 기준값이 유지되고 부호에 따라 이동 방향이 바뀐다. |
| V4-C | 임의로 정한 발화 길이 및 품질 지표를 따로 비교한다. 한 항목의 개선이 다른 항목의 개선을 보장하지 않는다. |

## 실습
V71에서 두 행의 크기를 같은 비율로 변경하면 전체 코사인이 어떻게 변하는지 확인한다. V14에서는 영점과 양수/음수 조절의 차이를 살핀다. V4-C에서는 길이 오차와 명료도 변화가 서로 다른 방향을 갖는 경우를 시험한다.

모든 값은 설명용으로 임의 작성했다. 실제 음성 특징, 모델의 내부 값, 측정된 성능 수치가 아니다. V71/V14/V4-C의 실제 구현이나 음성 합성 기능을 제공하지 않는다. 자체 코드의 재이용 라이선스는 소유자 결정 전 지정하지 않는다.
