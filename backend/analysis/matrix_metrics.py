from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from statistics import mean
from typing import Any, Iterable, Sequence

import numpy as np

from .audio_metrics import analyze_audio

VOICE_NAMES = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"]
STYLE_RE = re.compile(r"^(M[1-5]|F[1-5])TTL_(M[1-5]|F[1-5])DP$")

TIMING_METRICS = [
    "duration_seconds",
    "active_span_seconds",
    "speech_ratio",
    "pause_ratio",
    "pause_count",
    "pause_total_seconds",
    "mean_pause_seconds",
    "max_pause_seconds",
    "speech_burst_count",
    "mean_speech_burst_seconds",
]
PITCH_METRICS = [
    "f0_mean_hz",
    "f0_median_hz",
    "f0_std_hz",
    "f0_range_hz",
    "f0_start_mean_hz",
    "f0_end_mean_hz",
    "f0_end_minus_start_hz",
    "f0_end_minus_start_semitones",
    "voiced_ratio",
]
ENERGY_METRICS = ["rms_mean", "rms_std", "rms_peak"]
SPECTRAL_METRICS = [
    "spectral_centroid_mean_hz",
    "spectral_centroid_std_hz",
    "spectral_bandwidth_mean_hz",
    "spectral_bandwidth_std_hz",
    "spectral_rolloff_mean_hz",
    "spectral_flatness_mean",
    "zero_crossing_rate_mean",
]
MFCC_METRICS = [f"mfcc_{i:02d}_mean" for i in range(1, 14)]
NUMERIC_METRICS = TIMING_METRICS + PITCH_METRICS + ENERGY_METRICS + SPECTRAL_METRICS + MFCC_METRICS


def parse_axes(path: str | Path) -> tuple[str, str]:
    stem = Path(path).stem
    match = STYLE_RE.match(stem)
    if not match:
        raise ValueError(f"not a TTL/DP matrix filename: {stem}")
    return match.group(1), match.group(2)


def _clean_number(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def analyze_matrix(
    matrix_dir: str | Path,
    *,
    output_json: str | Path | None = None,
    output_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    matrix_dir = Path(matrix_dir).expanduser().resolve()
    wav_paths = sorted(matrix_dir.glob("*TTL_*DP.wav"))
    if not wav_paths:
        raise FileNotFoundError(f"no TTL/DP WAV files found in {matrix_dir}")

    records: list[dict[str, Any]] = []
    for wav_path in wav_paths:
        ttl, dp = parse_axes(wav_path)
        metrics = analyze_audio(wav_path).to_dict()
        records.append(
            {
                "id": wav_path.stem,
                "ttl": ttl,
                "dp": dp,
                "wav": wav_path.name,
                **{key: _clean_number(value) for key, value in metrics.items()},
            }
        )

    order = {name: i for i, name in enumerate(VOICE_NAMES)}
    records.sort(key=lambda row: (order[row["ttl"]], order[row["dp"]]))

    if output_json is not None:
        output_json = Path(output_json).expanduser().resolve()
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if output_csv is not None:
        output_csv = Path(output_csv).expanduser().resolve()
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(records[0].keys())
        with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    return records


def _empty_decomposition() -> dict[str, float | None]:
    return {
        "ttl_share": None,
        "dp_share": None,
        "interaction_share": None,
        "ttl_effect_std": None,
        "dp_effect_std": None,
        "global_mean": None,
    }


def _balanced_axis_decomposition(records: list[dict[str, Any]], metric: str) -> dict[str, float | None]:
    usable = [row for row in records if row.get(metric) is not None]
    if len(usable) != 100:
        return _empty_decomposition()

    grid = np.full((10, 10), np.nan, dtype=np.float64)
    index = {name: i for i, name in enumerate(VOICE_NAMES)}
    for row in usable:
        grid[index[row["ttl"]], index[row["dp"]]] = float(row[metric])
    if np.isnan(grid).any():
        return _empty_decomposition()

    global_mean = float(np.mean(grid))
    ttl_means = np.mean(grid, axis=1)
    dp_means = np.mean(grid, axis=0)
    ss_total = float(np.sum((grid - global_mean) ** 2))
    ss_ttl = float(grid.shape[1] * np.sum((ttl_means - global_mean) ** 2))
    ss_dp = float(grid.shape[0] * np.sum((dp_means - global_mean) ** 2))
    residual = grid - ttl_means[:, None] - dp_means[None, :] + global_mean
    ss_interaction = float(np.sum(residual**2))

    if ss_total <= 1e-15:
        ttl_share = dp_share = interaction_share = 0.0
    else:
        ttl_share = ss_ttl / ss_total
        dp_share = ss_dp / ss_total
        interaction_share = ss_interaction / ss_total

    return {
        "ttl_share": ttl_share,
        "dp_share": dp_share,
        "interaction_share": interaction_share,
        "ttl_effect_std": float(np.std(ttl_means)),
        "dp_effect_std": float(np.std(dp_means)),
        "global_mean": global_mean,
    }


def _balanced_feature_group_decomposition(
    records: list[dict[str, Any]], metrics: Sequence[str]
) -> dict[str, Any]:
    if len(records) != 100:
        return {"ttl_share": None, "dp_share": None, "interaction_share": None, "features": list(metrics)}

    index = {name: i for i, name in enumerate(VOICE_NAMES)}
    cube = np.full((10, 10, len(metrics)), np.nan, dtype=np.float64)
    for row in records:
        if any(row.get(metric) is None for metric in metrics):
            continue
        cube[index[row["ttl"]], index[row["dp"]], :] = [float(row[m]) for m in metrics]
    if np.isnan(cube).any():
        return {"ttl_share": None, "dp_share": None, "interaction_share": None, "features": list(metrics)}

    flattened = cube.reshape(-1, cube.shape[-1])
    scale = np.std(flattened, axis=0)
    keep = scale > 1e-12
    if not np.any(keep):
        return {"ttl_share": 0.0, "dp_share": 0.0, "interaction_share": 0.0, "features": []}

    standardized = (cube[:, :, keep] - np.mean(flattened[:, keep], axis=0)) / scale[keep]
    global_mean = np.mean(standardized, axis=(0, 1))
    ttl_means = np.mean(standardized, axis=1)
    dp_means = np.mean(standardized, axis=0)
    ss_total = float(np.sum((standardized - global_mean) ** 2))
    ss_ttl = float(standardized.shape[1] * np.sum((ttl_means - global_mean) ** 2))
    ss_dp = float(standardized.shape[0] * np.sum((dp_means - global_mean) ** 2))
    residual = standardized - ttl_means[:, None, :] - dp_means[None, :, :] + global_mean
    ss_interaction = float(np.sum(residual**2))

    return {
        "ttl_share": ss_ttl / ss_total if ss_total else 0.0,
        "dp_share": ss_dp / ss_total if ss_total else 0.0,
        "interaction_share": ss_interaction / ss_total if ss_total else 0.0,
        "features": [metric for metric, use in zip(metrics, keep, strict=True) if use],
    }


def summarize_axis_effects(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    summary: dict[str, Any] = {
        "record_count": len(rows),
        "voice_order": VOICE_NAMES,
        "metrics": {},
        "feature_groups": {},
    }

    for metric in NUMERIC_METRICS:
        decomposition = _balanced_axis_decomposition(rows, metric)
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        decomposition["min"] = min(values) if values else None
        decomposition["max"] = max(values) if values else None
        decomposition["mean"] = mean(values) if values else None
        summary["metrics"][metric] = decomposition

    summary["feature_groups"]["mfcc_mean"] = _balanced_feature_group_decomposition(rows, MFCC_METRICS)
    summary["feature_groups"]["spectral_shape"] = _balanced_feature_group_decomposition(rows, SPECTRAL_METRICS)
    summary["feature_groups"]["pitch_shape"] = _balanced_feature_group_decomposition(
        rows,
        ["f0_mean_hz", "f0_std_hz", "f0_range_hz", "f0_end_minus_start_semitones"],
    )
    summary["feature_groups"]["timing_shape"] = _balanced_feature_group_decomposition(
        rows,
        ["duration_seconds", "pause_total_seconds", "pause_count", "mean_speech_burst_seconds"],
    )
    return summary


def write_axis_summary(records: Iterable[dict[str, Any]], output_path: str | Path) -> dict[str, Any]:
    summary = summarize_axis_effects(records)
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
