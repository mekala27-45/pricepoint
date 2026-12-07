"""Compare a new feature batch with the training reference and report drift.

Numeric contract features use the training-quantile PSI from ``drift.psi``.
Categorical columns use PSI over category shares. Every category seen in either
batch is its own bucket, so a category absent from training counts as a shift.
Both add 0.5 to every bucket count, which keeps empty buckets finite.
Thresholds live in a JSON config, so the alert policy is reviewed in one place.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from pricepoint_core.schemas import FEATURE_NAMES

from pricepoint_monitor.drift import psi

Status = Literal["ok", "warn", "alert"]
THRESHOLD_KEYS = (
    "numeric_psi_warn",
    "numeric_psi_alert",
    "categorical_psi_warn",
    "categorical_psi_alert",
)
METHOD = (
    "Population stability index of the current batch against the training reference. "
    "Numeric features use reference-quantile bins with open tails. Categorical features "
    "use category shares, with unseen categories as their own bucket. Every bucket count "
    "gets 0.5 added. A value above the warn or alert threshold sets that status."
)


@dataclass(frozen=True)
class DriftConfig:
    numeric_psi_warn: float
    numeric_psi_alert: float
    categorical_psi_warn: float
    categorical_psi_alert: float
    numeric_bins: int = 10
    categorical_features: tuple[str, ...] = ("category",)

    def __post_init__(self) -> None:
        for kind in ("numeric", "categorical"):
            warn = getattr(self, f"{kind}_psi_warn")
            alert = getattr(self, f"{kind}_psi_alert")
            if not (math.isfinite(warn) and math.isfinite(alert) and 0 < warn <= alert):
                raise ValueError(f"{kind} PSI thresholds need 0 < warn <= alert")
        if self.numeric_bins < 2:
            raise ValueError("At least two numeric bins are required")
        if len(set(self.categorical_features)) != len(self.categorical_features):
            raise ValueError("Categorical features must be distinct")
        overlap = set(self.categorical_features) & set(FEATURE_NAMES)
        if overlap:
            raise ValueError("Contract features are numeric: " + ", ".join(sorted(overlap)))

    @classmethod
    def load(cls, path: Path) -> DriftConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        expected = {"schema_version", "numeric_bins", "categorical_features", "thresholds"}
        if not isinstance(raw, dict) or set(raw) != expected or raw["schema_version"] != "1":
            raise ValueError(f"{path}: expected schema_version 1 with keys {sorted(expected)}")
        thresholds = raw["thresholds"]
        if not isinstance(thresholds, dict) or set(thresholds) != set(THRESHOLD_KEYS):
            raise ValueError(f"{path}: thresholds must name exactly {list(THRESHOLD_KEYS)}")
        values = {key: thresholds[key] for key in THRESHOLD_KEYS}
        bins = raw["numeric_bins"]
        categorical = raw["categorical_features"]
        if (
            any(isinstance(v, bool) or not isinstance(v, int | float) for v in values.values())
            or isinstance(bins, bool)
            or not isinstance(bins, int)
            or not isinstance(categorical, list)
            or not all(isinstance(name, str) for name in categorical)
        ):
            raise ValueError(f"{path}: thresholds are numbers, bins an integer, features strings")
        return cls(
            **{key: float(value) for key, value in values.items()},
            numeric_bins=bins,
            categorical_features=tuple(categorical),
        )


def categorical_psi(reference: Sequence[str], current: Sequence[str]) -> float:
    """PSI over category shares; a category missing from one batch still has a bucket."""
    if not reference or not current:
        raise ValueError("Category inputs must be nonempty")
    reference_counts, current_counts = Counter(reference), Counter(current)
    categories = sorted(set(reference_counts) | set(current_counts))
    rh = np.array([reference_counts[name] for name in categories], dtype=float) + 0.5
    ch = np.array([current_counts[name] for name in categories], dtype=float) + 0.5
    rp, cp = rh / rh.sum(), ch / ch.sum()
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def _status(value: float, warn: float, alert: float) -> Status:
    if value > alert:
        return "alert"
    if value > warn:
        return "warn"
    return "ok"


def _check(frame: pl.DataFrame, label: str, columns: Sequence[str]) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise ValueError(f"{label} batch is missing columns: {', '.join(missing)}")
    if frame.height == 0:
        raise ValueError(f"{label} batch is empty")
    nulls = [name for name in columns if frame[name].null_count()]
    if nulls:
        raise ValueError(f"{label} batch has missing values in: {', '.join(nulls)}")


def drift_report(
    reference: pl.DataFrame,
    current: pl.DataFrame,
    config: DriftConfig,
    numeric: Sequence[str] = FEATURE_NAMES,
) -> dict[str, Any]:
    """Score every numeric and categorical feature; any alert sets drift_detected."""
    columns = [*numeric, *config.categorical_features]
    _check(reference, "reference", columns)
    _check(current, "current", columns)
    features: list[dict[str, Any]] = []
    for name in numeric:
        try:
            value = psi(reference[name].to_numpy(), current[name].to_numpy(), config.numeric_bins)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        status = _status(value, config.numeric_psi_warn, config.numeric_psi_alert)
        features.append({"name": name, "kind": "numeric", "psi": value, "status": status})
    for name in config.categorical_features:
        value = categorical_psi(
            [str(item) for item in reference[name].to_list()],
            [str(item) for item in current[name].to_list()],
        )
        status = _status(value, config.categorical_psi_warn, config.categorical_psi_alert)
        features.append({"name": name, "kind": "categorical", "psi": value, "status": status})
    alerts = [row["name"] for row in features if row["status"] == "alert"]
    return {
        "schema_version": "1",
        "method": METHOD,
        "reference_rows": reference.height,
        "current_rows": current.height,
        "config": {**asdict(config), "categorical_features": list(config.categorical_features)},
        "features": features,
        "warnings": [row["name"] for row in features if row["status"] == "warn"],
        "alerts": alerts,
        "drift_detected": bool(alerts),
    }


def write_drift_report(
    reference_path: Path, current_path: Path, config_path: Path, output_path: Path
) -> dict[str, Any]:
    """Read both Parquet batches, score them, and replace the JSON report atomically."""
    config = DriftConfig.load(config_path)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "reference": str(reference_path),
        "current": str(current_path),
        "config_path": str(config_path),
        **drift_report(pl.read_parquet(reference_path), pl.read_parquet(current_path), config),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return report
