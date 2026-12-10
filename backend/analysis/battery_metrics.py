from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable


def _aggregate_shares(items: Iterable[dict[str, Any]]) -> dict[str, float | None]:
    rows = []
    for item in items:
        ttl = item.get("ttl_share")
        dp = item.get("dp_share")
        interaction = item.get("interaction_share")
        if ttl is None or dp is None or interaction is None:
            continue
        # A 0/0/0 decomposition means the metric had no variance in that probe,
        # so it carries no evidence about TTL vs DP and must not dilute averages.
        if abs(float(ttl)) + abs(float(dp)) + abs(float(interaction)) <= 1e-12:
            continue
        rows.append(item)
    if not rows:
        return {
            "ttl_share_mean": None,
            "dp_share_mean": None,
            "interaction_share_mean": None,
            "ttl_share_median": None,
            "dp_share_median": None,
            "interaction_share_median": None,
        }
    ttl = [float(row["ttl_share"]) for row in rows]
    dp = [float(row["dp_share"]) for row in rows]
    inter = [float(row["interaction_share"]) for row in rows]
    return {
        "ttl_share_mean": mean(ttl),
        "dp_share_mean": mean(dp),
        "interaction_share_mean": mean(inter),
        "ttl_share_median": median(ttl),
        "dp_share_median": median(dp),
        "interaction_share_median": median(inter),
    }


def build_battery_summary(probe_payloads: Iterable[dict[str, Any]]) -> dict[str, Any]:
    probes = list(probe_payloads)
    if not probes:
        raise ValueError("no completed probes")

    metric_names = sorted(
        set.intersection(*(set(probe["summary"]["metrics"].keys()) for probe in probes))
    )
    group_names = sorted(
        set.intersection(*(set(probe["summary"].get("feature_groups", {}).keys()) for probe in probes))
    )

    aggregate_metrics = {
        metric: _aggregate_shares(probe["summary"]["metrics"][metric] for probe in probes)
        for metric in metric_names
    }
    aggregate_groups = {
        group: _aggregate_shares(probe["summary"]["feature_groups"][group] for probe in probes)
        for group in group_names
    }

    return {
        "version": "0.2.0",
        "probe_count": len(probes),
        "record_count": sum(int(probe["summary"].get("record_count", 0)) for probe in probes),
        "probes": probes,
        "aggregate_metrics": aggregate_metrics,
        "aggregate_feature_groups": aggregate_groups,
    }


def write_battery_summary(probe_payloads: Iterable[dict[str, Any]], output_path: str | Path) -> dict[str, Any]:
    summary = build_battery_summary(probe_payloads)
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
