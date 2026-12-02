from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path


def dispatch_alerts(
    alerts: list[dict],
    output_json_path: Path,
    webhook_url: str | None = None,
    dry_run: bool = True,
    timeout_sec: float = 5.0,
) -> dict[str, object]:
    """Persist alert payloads to JSON and optionally POST each payload to a webhook endpoint."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(alerts, indent=2), encoding="utf-8")

    if dry_run or not webhook_url:
        return {
            "mode": "dry_run",
            "alerts_written": len(alerts),
            "delivered": 0,
            "failed": 0,
            "payload_path": str(output_json_path),
        }

    delivered = 0
    failed = 0
    for payload in alerts:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if 200 <= resp.status < 300:
                    delivered += 1
                else:
                    failed += 1
        except urllib.error.URLError:
            failed += 1

    return {
        "mode": "live_webhook",
        "alerts_written": len(alerts),
        "delivered": delivered,
        "failed": failed,
        "payload_path": str(output_json_path),
    }
