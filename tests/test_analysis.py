from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from backend.analysis.audio_metrics import analyze_audio
from backend.analysis.matrix_metrics import VOICE_NAMES, summarize_axis_effects


def test_audio_metrics_detects_duration_and_pitch(tmp_path: Path) -> None:
    sr = 22050
    seconds = 1.0
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    y = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    path = tmp_path / "tone.wav"
    sf.write(path, y, sr)

    metrics = analyze_audio(path, fmin_hz=100.0, fmax_hz=400.0)
    assert abs(metrics.duration_seconds - 1.0) < 0.01
    assert metrics.f0_mean_hz is not None
    assert abs(metrics.f0_mean_hz - 220.0) < 5.0
    assert metrics.speech_ratio > 0.9
    assert metrics.spectral_centroid_mean_hz > 0.0
    assert np.isfinite(metrics.mfcc_01_mean)
    assert np.isfinite(metrics.mfcc_13_mean)


def test_axis_decomposition_separates_ttl_and_dp_effects() -> None:
    records = []
    for ti, ttl in enumerate(VOICE_NAMES):
        for di, dp in enumerate(VOICE_NAMES):
            records.append(
                {
                    "ttl": ttl,
                    "dp": dp,
                    "duration_seconds": 2.0 + di * 0.1,
                    "f0_mean_hz": 100.0 + ti * 10.0,
                    "f0_median_hz": 100.0 + ti * 10.0,
                    "f0_std_hz": 10.0,
                    "f0_range_hz": 30.0,
                    "voiced_ratio": 0.8,
                    "rms_mean": 0.1,
                    "rms_std": 0.02,
                    "rms_peak": 0.3,
                    "speech_ratio": 0.9,
                    "pause_ratio": 0.1,
                    "pause_count": 1,
                    "mean_pause_seconds": 0.1,
                    **{f"mfcc_{i:02d}_mean": float(ti * i) for i in range(1, 14)},
                }
            )

    summary = summarize_axis_effects(records)
    duration = summary["metrics"]["duration_seconds"]
    pitch = summary["metrics"]["f0_mean_hz"]

    assert duration["dp_share"] is not None and duration["dp_share"] > 0.999
    assert duration["ttl_share"] is not None and duration["ttl_share"] < 1e-10
    assert pitch["ttl_share"] is not None and pitch["ttl_share"] > 0.999
    assert pitch["dp_share"] is not None and pitch["dp_share"] < 1e-10

    mfcc = summary["feature_groups"]["mfcc_mean"]
    assert mfcc["ttl_share"] is not None and mfcc["ttl_share"] > 0.999
    assert mfcc["dp_share"] is not None and mfcc["dp_share"] < 1e-10
