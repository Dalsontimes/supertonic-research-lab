from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class AudioMetrics:
    duration_seconds: float
    active_span_seconds: float
    sample_rate: int
    f0_mean_hz: float | None
    f0_median_hz: float | None
    f0_std_hz: float | None
    f0_min_hz: float | None
    f0_max_hz: float | None
    f0_range_hz: float | None
    f0_p10_hz: float | None
    f0_p90_hz: float | None
    f0_p90_p10_semitones: float | None
    f0_start_mean_hz: float | None
    f0_end_mean_hz: float | None
    f0_end_minus_start_hz: float | None
    f0_end_minus_start_semitones: float | None
    f0_final_slope_semitones: float | None
    voiced_ratio: float
    rms_mean: float
    rms_std: float
    rms_peak: float
    speech_ratio: float
    pause_ratio: float
    pause_count: int
    pause_total_seconds: float
    mean_pause_seconds: float
    max_pause_seconds: float
    speech_burst_count: int
    mean_speech_burst_seconds: float
    leading_silence_seconds: float
    trailing_silence_seconds: float
    spectral_centroid_mean_hz: float
    spectral_centroid_std_hz: float
    spectral_bandwidth_mean_hz: float
    spectral_bandwidth_std_hz: float
    spectral_rolloff_mean_hz: float
    spectral_flatness_mean: float
    zero_crossing_rate_mean: float
    mfcc_01_mean: float
    mfcc_02_mean: float
    mfcc_03_mean: float
    mfcc_04_mean: float
    mfcc_05_mean: float
    mfcc_06_mean: float
    mfcc_07_mean: float
    mfcc_08_mean: float
    mfcc_09_mean: float
    mfcc_10_mean: float
    mfcc_11_mean: float
    mfcc_12_mean: float
    mfcc_13_mean: float

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)


def _mono_float32(path: Path) -> tuple[np.ndarray, int]:
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError(f"empty audio file: {path}")
    if not np.isfinite(y).all():
        raise ValueError(f"audio contains NaN/Inf: {path}")
    return y, int(sr)


def _run_lengths(mask: np.ndarray) -> list[tuple[bool, int, int]]:
    if mask.size == 0:
        return []
    runs: list[tuple[bool, int, int]] = []
    start = 0
    value = bool(mask[0])
    for i in range(1, mask.size):
        current = bool(mask[i])
        if current != value:
            runs.append((value, start, i))
            start = i
            value = current
    runs.append((value, start, mask.size))
    return runs


def _mean_or_none(values: np.ndarray) -> float | None:
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else None


def analyze_audio(
    path: str | Path,
    *,
    silence_db: float = -35.0,
    min_pause_seconds: float = 0.08,
    fmin_hz: float = 55.0,
    fmax_hz: float = 500.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> AudioMetrics:
    """Measure pitch, timing, energy and timbre descriptors for one rendered WAV.

    Internal pauses are measured only inside the active speech span so file
    padding does not masquerade as speaking rhythm. Spectral/MFCC descriptors
    are deliberately lightweight and deterministic; they are a timbre probe,
    not a replacement for a learned speaker embedding.
    """

    path = Path(path).expanduser().resolve()
    y, sr = _mono_float32(path)
    duration = float(y.size / sr)

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    rms_peak = float(np.max(rms)) if rms.size else 0.0
    if rms_peak > 0.0:
        rms_db = librosa.amplitude_to_db(rms, ref=np.max, top_db=80.0)
        speech_mask = rms_db > silence_db
    else:
        speech_mask = np.zeros_like(rms, dtype=bool)

    speech_ratio = float(np.mean(speech_mask)) if speech_mask.size else 0.0
    frame_seconds = hop_length / sr

    if np.any(speech_mask):
        active_indices = np.flatnonzero(speech_mask)
        first = int(active_indices[0])
        last = int(active_indices[-1])
        active_span = speech_mask[first : last + 1]
        pause_mask = ~active_span
        active_span_seconds = float(active_span.size * frame_seconds)
        pause_ratio = float(np.mean(pause_mask)) if pause_mask.size else 0.0

        pause_lengths: list[float] = []
        min_pause_frames = max(1, int(np.ceil(min_pause_seconds / frame_seconds)))
        for is_pause, start, end in _run_lengths(pause_mask):
            frames = end - start
            if is_pause and frames >= min_pause_frames:
                pause_lengths.append(frames * frame_seconds)

        pause_total = float(np.sum(pause_lengths)) if pause_lengths else 0.0
        burst_count = len(pause_lengths) + 1
        speech_time_inside_span = max(0.0, active_span_seconds - pause_total)
        mean_burst = speech_time_inside_span / burst_count if burst_count else 0.0
        leading_silence = first * frame_seconds
        trailing_silence = max(0.0, (speech_mask.size - 1 - last) * frame_seconds)
    else:
        active_span_seconds = 0.0
        pause_ratio = 1.0
        pause_lengths = [duration] if duration >= min_pause_seconds else []
        pause_total = float(np.sum(pause_lengths)) if pause_lengths else 0.0
        burst_count = 0
        mean_burst = 0.0
        leading_silence = duration
        trailing_silence = 0.0

    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=fmin_hz,
        fmax=fmax_hz,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        center=True,
    )
    valid_f0 = f0[np.isfinite(f0)] if f0 is not None else np.array([], dtype=np.float64)
    voiced_ratio = float(np.mean(voiced_flag)) if voiced_flag is not None and voiced_flag.size else 0.0

    if valid_f0.size:
        f0_mean = float(np.mean(valid_f0))
        f0_median = float(np.median(valid_f0))
        f0_std = float(np.std(valid_f0))
        f0_min = float(np.min(valid_f0))
        f0_max = float(np.max(valid_f0))
        f0_range = f0_max - f0_min
        f0_p10 = float(np.percentile(valid_f0, 10.0))
        f0_p90 = float(np.percentile(valid_f0, 90.0))
        f0_p90_p10_semitones = float(12.0 * np.log2(f0_p90 / f0_p10)) if f0_p10 > 0.0 else None
        edge_count = max(1, int(np.ceil(valid_f0.size * 0.2)))
        f0_start = _mean_or_none(valid_f0[:edge_count])
        f0_end = _mean_or_none(valid_f0[-edge_count:])
        if f0_start is not None and f0_end is not None and f0_start > 0 and f0_end > 0:
            f0_delta = f0_end - f0_start
            f0_delta_semitones = float(12.0 * np.log2(f0_end / f0_start))
        else:
            f0_delta = None
            f0_delta_semitones = None

        if valid_f0.size >= 3:
            final_count = max(3, int(np.ceil(valid_f0.size * 0.20)))
            final_f0 = valid_f0[-final_count:]
            final_st = 12.0 * np.log2(final_f0)
            final_x = np.linspace(0.0, 1.0, final_st.size, dtype=np.float64)
            f0_final_slope_semitones = float(np.polyfit(final_x, final_st, 1)[0])
        else:
            f0_final_slope_semitones = None
    else:
        f0_mean = f0_median = f0_std = f0_min = f0_max = f0_range = None
        f0_p10 = f0_p90 = f0_p90_p10_semitones = None
        f0_start = f0_end = f0_delta = f0_delta_semitones = None
        f0_final_slope_semitones = None

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=y, n_fft=frame_length, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=frame_length, hop_length=hop_length)
    mfcc_means = np.mean(mfcc, axis=1).astype(np.float64)

    return AudioMetrics(
        duration_seconds=duration,
        active_span_seconds=active_span_seconds,
        sample_rate=sr,
        f0_mean_hz=f0_mean,
        f0_median_hz=f0_median,
        f0_std_hz=f0_std,
        f0_min_hz=f0_min,
        f0_max_hz=f0_max,
        f0_range_hz=f0_range,
        f0_p10_hz=f0_p10,
        f0_p90_hz=f0_p90,
        f0_p90_p10_semitones=f0_p90_p10_semitones,
        f0_start_mean_hz=f0_start,
        f0_end_mean_hz=f0_end,
        f0_end_minus_start_hz=f0_delta,
        f0_end_minus_start_semitones=f0_delta_semitones,
        f0_final_slope_semitones=f0_final_slope_semitones,
        voiced_ratio=voiced_ratio,
        rms_mean=float(np.mean(rms)) if rms.size else 0.0,
        rms_std=float(np.std(rms)) if rms.size else 0.0,
        rms_peak=rms_peak,
        speech_ratio=speech_ratio,
        pause_ratio=pause_ratio,
        pause_count=len(pause_lengths),
        pause_total_seconds=pause_total,
        mean_pause_seconds=float(np.mean(pause_lengths)) if pause_lengths else 0.0,
        max_pause_seconds=float(np.max(pause_lengths)) if pause_lengths else 0.0,
        speech_burst_count=burst_count,
        mean_speech_burst_seconds=float(mean_burst),
        leading_silence_seconds=float(leading_silence),
        trailing_silence_seconds=float(trailing_silence),
        spectral_centroid_mean_hz=float(np.mean(centroid)),
        spectral_centroid_std_hz=float(np.std(centroid)),
        spectral_bandwidth_mean_hz=float(np.mean(bandwidth)),
        spectral_bandwidth_std_hz=float(np.std(bandwidth)),
        spectral_rolloff_mean_hz=float(np.mean(rolloff)),
        spectral_flatness_mean=float(np.mean(flatness)),
        zero_crossing_rate_mean=float(np.mean(zcr)),
        **{f"mfcc_{i + 1:02d}_mean": float(mfcc_means[i]) for i in range(13)},
    )
