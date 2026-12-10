from __future__ import annotations

from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class ProsodyProbe:
    id: str
    title: str
    purpose: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


PROSODY_PROBES: tuple[ProsodyProbe, ...] = (
    ProsodyProbe(
        id="p1_statement",
        title="짧은 평서문",
        purpose="기본 음고·음색·총 발화시간의 기준선",
        text="오늘은 바람이 참 좋습니다.",
    ),
    ProsodyProbe(
        id="p2_commas",
        title="쉼표 리듬",
        purpose="짧은 구절 사이의 내부 휴지와 시간 배분",
        text="오늘 아침에는, 창문을 열고, 잠시 숨을 고른 뒤, 천천히 밖으로 나갔습니다.",
    ),
    ProsodyProbe(
        id="p3_question",
        title="질문 억양",
        purpose="문장 말단 상승·F0 범위와 시간 골격의 분리",
        text="지금 출발하면, 저녁이 되기 전에 도착할 수 있을까요?",
    ),
    ProsodyProbe(
        id="p4_contrast",
        title="대조와 강조",
        purpose="강조 구간의 에너지·음고 변화와 문장 내부 속도",
        text="나는 빠르게 말하지 않습니다. 중요한 말은 조금 더 천천히, 그리고 분명하게 전합니다.",
    ),
    ProsodyProbe(
        id="p5_alternating",
        title="장단 구절 교대",
        purpose="짧은 절과 긴 절이 번갈아 나올 때의 휴지·리듬 안정성",
        text="짧게 말합니다. 그리고 조금 더 길게 이어서 설명합니다. 다시 멈추고, 마지막 문장을 천천히 마칩니다.",
    ),
)

PROBE_BY_ID = {probe.id: probe for probe in PROSODY_PROBES}
PROBE_ID_RE = re.compile(r"^p[1-5]_[a-z]+$")


def get_probe(probe_id: str) -> ProsodyProbe:
    try:
        return PROBE_BY_ID[probe_id]
    except KeyError as exc:
        raise ValueError(f"unknown prosody probe: {probe_id}") from exc
