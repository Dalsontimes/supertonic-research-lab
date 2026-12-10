from __future__ import annotations

from backend.analysis.battery_metrics import build_battery_summary
from backend.analysis.probes import PROSODY_PROBES, get_probe


def test_probe_battery_has_five_unique_probes() -> None:
    assert len(PROSODY_PROBES) == 5
    assert len({probe.id for probe in PROSODY_PROBES}) == 5
    assert get_probe("p3_question").text.endswith("?")


def test_battery_summary_averages_probe_axis_shares() -> None:
    payloads = []
    for i, probe in enumerate(PROSODY_PROBES):
        payloads.append(
            {
                "probe": probe.to_dict(),
                "summary": {
                    "record_count": 100,
                    "metrics": {
                        "duration_seconds": {
                            "ttl_share": 0.0,
                            "dp_share": 1.0,
                            "interaction_share": 0.0,
                        },
                        "pause_total_seconds": {
                            "ttl_share": 0.0 if i == 0 else 0.3,
                            "dp_share": 0.0 if i == 0 else 0.4,
                            "interaction_share": 0.0 if i == 0 else 0.3,
                        },
                    },
                    "feature_groups": {
                        "mfcc_mean": {
                            "ttl_share": 0.8 + i * 0.01,
                            "dp_share": 0.02,
                            "interaction_share": 0.18 - i * 0.01,
                        }
                    },
                },
            }
        )

    result = build_battery_summary(payloads)
    assert result["probe_count"] == 5
    assert result["record_count"] == 500
    assert result["aggregate_metrics"]["duration_seconds"]["dp_share_mean"] == 1.0
    pause = result["aggregate_metrics"]["pause_total_seconds"]
    assert abs(pause["ttl_share_mean"] - 0.3) < 1e-12
    assert abs(pause["dp_share_mean"] - 0.4) < 1e-12
    assert abs(pause["interaction_share_mean"] - 0.3) < 1e-12
    assert abs(result["aggregate_feature_groups"]["mfcc_mean"]["ttl_share_mean"] - 0.82) < 1e-12
