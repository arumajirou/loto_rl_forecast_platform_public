"""Conservative screening: metadata never grants runtime certification."""

from typing import Any


def classify(record: dict[str, Any]) -> dict[str, Any]:
    tags = {str(t).lower() for t in record.get("tags", [])}
    # Exact metadata tags are evidence of a claim, not validated capability.
    hints = []
    if "time-series-forecasting" in tags:
        hints.append("forecasting tag; inspect pinned card and interface")
    if "stable-baselines3" in tags or record.get("library_name") == "stable-baselines3":
        hints.append("SB3 metadata; observation/action spaces not established")
    if (
        "reinforcement-learning" in tags
        or record.get("pipeline_tag") == "reinforcement-learning"
    ):
        hints.append("RL task metadata; does not establish forecasting")
    missing = [k for k in ("revision", "license") if not record.get(k)]
    missing += [
        "pinned_card",
        "observation_space",
        "action_space",
        "artifact_format",
        "runtime_evidence",
    ]
    return {
        "model_id": record["model_id"],
        "revision": record.get("revision"),
        "category": "UNKNOWN",
        "status": "DISCOVERED",
        "hints": hints,
        "missing": missing,
        "runtime_verified": False,
    }
