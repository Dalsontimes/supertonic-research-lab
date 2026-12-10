from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

_BOUNDARY_CHARS = frozenset({",", "，", "、", ";", "；", ":", "："})
_TERMINAL_CHARS = frozenset({".", "!", "?", "。", "！", "？"})
_IGNORED_CHARS = _BOUNDARY_CHARS | _TERMINAL_CHARS | frozenset({" ", "\t", "\n", "\r"})


def boundary_fractions(text: str) -> list[float]:
    """Return relative text positions for internal punctuation boundaries.

    Fractions are measured over visible non-punctuation characters. This is not a
    forced alignment; it is a deterministic monotonic prior that lets us compare
    candidate renders of the *same* sentence without treating every internal
    silence as phrase spacing.
    """

    total_content = sum(1 for char in text if char not in _IGNORED_CHARS)
    if total_content <= 0:
        return []
    consumed = 0
    fractions: list[float] = []
    for char in text:
        if char in _BOUNDARY_CHARS:
            if 0 < consumed < total_content:
                fractions.append(float(consumed / total_content))
        elif char not in _IGNORED_CHARS:
            consumed += 1
    return fractions


def _run_lengths(mask: np.ndarray) -> list[tuple[bool, int, int]]:
    if mask.size == 0:
        return []
    runs: list[tuple[bool, int, int]] = []
    start = 0
    value = bool(mask[0])
    for index in range(1, mask.size):
        current = bool(mask[index])
        if current != value:
            runs.append((value, start, index))
            start = index
            value = current
    runs.append((value, start, mask.size))
    return runs


def analyze_punctuation_pauses(
    path: str | Path,
    text: str,
    *,
    silence_db: float = -35.0,
    min_silence_seconds: float = 0.035,
    frame_length: int = 2048,
    hop_length: int = 512,
    max_match_seconds: float = 0.80,
) -> dict[str, object]:
    """Measure silence specifically near internal punctuation boundaries.

    The matcher uses text-order fractions only as a monotonic prior. Silence runs
    are detected inside the active speech span, then greedily assigned to
    punctuation boundaries in order while preventing one silence run from being
    counted twice. The score is intended for controlled A/B renders of identical
    text, not as a general forced-alignment replacement.
    """

    boundaries = boundary_fractions(text)
    result: dict[str, object] = {
        "punctuation_boundary_count": len(boundaries),
        "punctuation_boundary_fractions": boundaries,
        "punctuation_pause_match_count": 0,
        "punctuation_pause_match_ratio": 0.0,
        "punctuation_pause_total_seconds": 0.0,
        "punctuation_pause_mean_seconds": 0.0,
        "punctuation_pause_max_seconds": 0.0,
        "punctuation_pause_mean_distance_seconds": None,
        "punctuation_pause_score": 0.0,
    }
    if not boundaries:
        return result

    path = Path(path).expanduser().resolve()
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) == 2:
        y = np.asarray(y).mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0 or not np.isfinite(y).all():
        return result

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    if not rms.size or float(np.max(rms)) <= 0.0:
        return result
    rms_db = librosa.amplitude_to_db(rms, ref=np.max, top_db=80.0)
    speech_mask = rms_db > silence_db
    if not np.any(speech_mask):
        return result

    active_indices = np.flatnonzero(speech_mask)
    first = int(active_indices[0])
    last = int(active_indices[-1])
    active_span = speech_mask[first : last + 1]
    active_frames = int(active_span.size)
    if active_frames <= 1:
        return result

    frame_seconds = float(hop_length / sr)
    active_seconds = float(active_frames * frame_seconds)
    min_frames = max(1, int(np.ceil(min_silence_seconds / frame_seconds)))
    silence_runs: list[dict[str, float | int]] = []
    for is_silence, start, end in _run_lengths(~active_span):
        frames = int(end - start)
        if not is_silence or frames < min_frames:
            continue
        midpoint = 0.5 * (start + end)
        silence_runs.append(
            {
                "start_frame": int(start),
                "end_frame": int(end),
                "mid_fraction": float(midpoint / active_frames),
                "duration_seconds": float(frames * frame_seconds),
            }
        )

    if not silence_runs:
        result["punctuation_detected_silence_run_count"] = 0
        return result

    matched: list[dict[str, float | int]] = []
    available = set(range(len(silence_runs)))
    # A fractional cap prevents implausible cross-sentence matches on long audio;
    # the absolute cap prevents the same on short audio.
    max_fraction_distance = min(0.16, max_match_seconds / max(active_seconds, 1e-9))
    for boundary_index, boundary in enumerate(boundaries):
        if not available:
            break
        run_index = min(
            available,
            key=lambda index: abs(float(silence_runs[index]["mid_fraction"]) - boundary),
        )
        run = silence_runs[run_index]
        distance_fraction = abs(float(run["mid_fraction"]) - boundary)
        distance_seconds = distance_fraction * active_seconds
        if distance_fraction > max_fraction_distance or distance_seconds > max_match_seconds:
            continue
        available.remove(run_index)
        duration_seconds = float(run["duration_seconds"])
        # Closer matches count more, while preserving pause duration as the main
        # quantity. A perfect match has weight 1; a match at the cap has e^-4.
        scale = max(max_fraction_distance, 1e-9)
        proximity_weight = float(np.exp(-4.0 * (distance_fraction / scale) ** 2))
        matched.append(
            {
                "boundary_index": int(boundary_index),
                "boundary_fraction": float(boundary),
                "silence_run_index": int(run_index),
                "silence_mid_fraction": float(run["mid_fraction"]),
                "distance_seconds": float(distance_seconds),
                "duration_seconds": duration_seconds,
                "weighted_duration_seconds": float(duration_seconds * proximity_weight),
            }
        )

    durations = [float(row["duration_seconds"]) for row in matched]
    distances = [float(row["distance_seconds"]) for row in matched]
    weighted = [float(row["weighted_duration_seconds"]) for row in matched]
    boundary_count = len(boundaries)
    result.update(
        {
            "punctuation_detected_silence_run_count": len(silence_runs),
            "punctuation_pause_match_count": len(matched),
            "punctuation_pause_match_ratio": float(len(matched) / boundary_count),
            "punctuation_pause_total_seconds": float(np.sum(durations)) if durations else 0.0,
            "punctuation_pause_mean_seconds": float(np.mean(durations)) if durations else 0.0,
            "punctuation_pause_max_seconds": float(np.max(durations)) if durations else 0.0,
            "punctuation_pause_mean_distance_seconds": float(np.mean(distances)) if distances else None,
            "punctuation_pause_score": float(np.sum(weighted) / boundary_count) if boundary_count else 0.0,
            "punctuation_pause_matches": matched,
        }
    )
    return result
