"""Read tagged provider charges. Keep them separate from worker-time estimates and allowances."""

import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .lag_ops_worker import write_json


def metered(lane, start, end):
    if lane["provider"] == "modal":
        cmd = [
            lane.get("modal_cli", "modal"),
            "billing",
            "report",
            "--profile",
            lane["profile"],
            "--start",
            start,
            "--end",
            end,
            "--resolution",
            "h",
            "--tag-names",
            "study",
            "--json",
        ]
        result = json.loads(subprocess.check_output(cmd, text=True, timeout=90, stderr=subprocess.PIPE))
        total = 0.0
        count = 0
        for row in result:
            tags = row.get("tags") or {}
            if isinstance(tags, str):
                tags = json.loads(tags)
            if tags.get("study") == "lag-window-v1":
                total += float(row["cost"])
                count += 1
        return dict(
            metered_usd=total,
            matched_lines=count,
            source="Modal hourly billing",
            status="metered" if count else "no tagged lines yet",
        )
    aws = json.loads(Path(lane["aws_config"]).read_text())
    filt = {"Tags": {"Key": "Study", "Values": ["lag-window-v1"], "MatchOptions": ["EQUALS"]}}
    cmd = [
        aws.get("aws_cli", "aws"),
        "--profile",
        aws["profile"],
        "--region",
        "us-east-1",
        "ce",
        "get-cost-and-usage",
        "--time-period",
        f"Start={start},End={end}",
        "--granularity",
        "DAILY",
        "--metrics",
        "UnblendedCost",
        "--filter",
        json.dumps(filt),
        "--output",
        "json",
    ]
    result = json.loads(subprocess.check_output(cmd, text=True, timeout=90, stderr=subprocess.PIPE))
    total = sum(float(r["Total"]["UnblendedCost"]["Amount"]) for r in result["ResultsByTime"])
    return dict(
        metered_usd=total if total else None,
        source="AWS Cost Explorer by Study tag",
        status="metered" if total else "awaiting tagged billing data",
    )


def refresh(root, lanes, now):
    path = root / "billing.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if old.get("at") and now - datetime.fromisoformat(old["at"]) < timedelta(hours=1):
        return old
    result = {"at": now.isoformat(), "accounts": old.get("accounts", {})}
    # Modal's hourly range is capped at seven days. This study ends within three.
    start = "2026-12-06"
    end = (now.astimezone(UTC).date() + timedelta(days=1)).isoformat()
    if now.date().isoformat() > "2026-12-11":
        end = "2026-12-12"
    for key, lane in lanes.items():
        if lane.get("provider") == "exchange":
            if lane.get("portable_billing"):
                result["accounts"][key] = lane["portable_billing"]
            continue
        if not lane.get("slots"):
            continue
        try:
            row = metered(lane, start, end)
            result["accounts"][key] = {**row, "as_of": now.isoformat()}
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            # Keep the last known bill when credentials expire or reports lag.
            result["accounts"][key] = {
                **result["accounts"].get(key, {}),
                "status": f"unavailable ({type(exc).__name__})",
            }
    write_json(path, result)
    return result
