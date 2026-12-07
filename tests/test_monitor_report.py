"""The batch drift report flags a shifted batch and leaves a same-distribution batch alone."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from pricepoint_core.cli import app
from pricepoint_core.schemas import FEATURE_NAMES
from pricepoint_monitor.report import (
    DriftConfig,
    categorical_psi,
    drift_report,
    write_drift_report,
)
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/drift.json"
CATEGORIES = ("bags", "decor", "kitchen")


def batch(
    rows: int,
    seed: int,
    *,
    shift: dict[str, float] | None = None,
    shares: tuple[float, ...] = (0.5, 0.3, 0.2),
) -> pl.DataFrame:
    """Independent standard normal features plus a category column, optionally shifted."""
    rng = np.random.default_rng(seed)
    columns: dict[str, object] = {
        name: rng.normal(0.0, 1.0, rows) + (shift or {}).get(name, 0.0) for name in FEATURE_NAMES
    }
    columns["category"] = rng.choice(CATEGORIES, size=rows, p=shares).tolist()
    return pl.DataFrame(columns)


@pytest.fixture(scope="module")
def config() -> DriftConfig:
    return DriftConfig.load(CONFIG)


@pytest.fixture(scope="module")
def reference() -> pl.DataFrame:
    return batch(5000, seed=1)


def test_same_distribution_batch_is_not_flagged(
    config: DriftConfig, reference: pl.DataFrame
) -> None:
    report = drift_report(reference, batch(2000, seed=2), config)
    assert not report["drift_detected"]
    assert report["alerts"] == [] and report["warnings"] == []
    assert [row["name"] for row in report["features"]] == [*FEATURE_NAMES, "category"]
    assert all(row["psi"] < config.numeric_psi_warn for row in report["features"])


def test_shifted_batch_flags_only_the_shifted_features(
    config: DriftConfig, reference: pl.DataFrame
) -> None:
    shifted = batch(2000, seed=3, shift={"price": 1.0, "lag1": -1.0}, shares=(0.2, 0.3, 0.5))
    report = drift_report(reference, shifted, config)
    assert report["drift_detected"]
    assert report["alerts"] == ["price", "lag1", "category"]
    statuses = {row["name"]: row["status"] for row in report["features"]}
    assert all(statuses[name] == "ok" for name in FEATURE_NAMES if name not in {"price", "lag1"})


def test_thresholds_come_from_config(config: DriftConfig, reference: pl.DataFrame) -> None:
    current = batch(2000, seed=4, shift={"price": 0.25})
    value = next(
        row["psi"]
        for row in drift_report(reference, current, config)["features"]
        if row["name"] == "price"
    )
    strict = replace(config, numeric_psi_warn=value / 4, numeric_psi_alert=value / 2)
    lenient = replace(config, numeric_psi_warn=value * 2, numeric_psi_alert=value * 4)
    assert drift_report(reference, current, strict)["alerts"] == ["price"]
    assert "price" not in drift_report(reference, current, lenient)["warnings"]
    assert not drift_report(reference, current, lenient)["drift_detected"]
    middle = replace(config, numeric_psi_warn=value / 2, numeric_psi_alert=value * 2)
    assert drift_report(reference, current, middle)["warnings"] == ["price"]


def test_categorical_psi_counts_an_unseen_category_as_a_shift() -> None:
    assert categorical_psi(["a", "b"] * 50, ["b", "a"] * 50) == 0
    assert categorical_psi(["a", "b"] * 50, ["a", "b"] * 40 + ["c"] * 20) > 0.25
    with pytest.raises(ValueError):
        categorical_psi([], ["a"])


def test_invalid_inputs_and_config_fail_with_named_causes(
    tmp_path: Path, config: DriftConfig, reference: pl.DataFrame
) -> None:
    with pytest.raises(ValueError, match="missing columns: price"):
        drift_report(reference, reference.drop("price"), config)
    with pytest.raises(ValueError, match="current batch is empty"):
        drift_report(reference, reference.head(0), config)
    with_null = reference.with_columns(pl.lit(None, dtype=pl.Float64).alias("lag2"))
    with pytest.raises(ValueError, match="missing values in: lag2"):
        drift_report(reference, with_null, config)
    with_nan = reference.with_columns(pl.lit(float("nan")).alias("lag4"))
    with pytest.raises(ValueError, match="lag4: "):
        drift_report(reference, with_nan, config)
    with pytest.raises(ValueError, match="warn <= alert"):
        replace(config, categorical_psi_warn=0.3, categorical_psi_alert=0.2)
    with pytest.raises(ValueError, match="two numeric bins"):
        replace(config, numeric_bins=1)
    with pytest.raises(ValueError, match="Contract features are numeric: price"):
        replace(config, categorical_features=("category", "price"))
    with pytest.raises(ValueError, match="must be distinct"):
        replace(config, categorical_features=("category", "category"))
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    del raw["thresholds"]["numeric_psi_alert"]
    broken = tmp_path / "drift.json"
    broken.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="thresholds must name exactly"):
        DriftConfig.load(broken)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["numeric_bins"] = True
    broken.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="bins an integer"):
        DriftConfig.load(broken)
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    raw["schema_version"] = "2"
    broken.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="expected schema_version 1"):
        DriftConfig.load(broken)


def test_cli_writes_report_and_fails_on_alert_only_when_asked(
    tmp_path: Path, reference: pl.DataFrame
) -> None:
    reference_path = tmp_path / "reference.parquet"
    reference.write_parquet(reference_path)
    steady, shifted = tmp_path / "steady.parquet", tmp_path / "shifted.parquet"
    batch(2000, seed=5).write_parquet(steady)
    batch(2000, seed=6, shift={"mean4": 1.5}).write_parquet(shifted)
    runner = CliRunner()

    def run(current: Path, output: Path, *flags: str) -> int:
        """Exit code of a run that finished by returning or by an explicit exit only."""
        arguments = [
            "drift",
            str(current),
            "--reference",
            str(reference_path),
            "--config",
            str(CONFIG),
            "--output",
            str(output),
            *flags,
        ]
        result = runner.invoke(app, arguments)
        assert result.exception is None or isinstance(result.exception, SystemExit), result.output
        assert output.exists()
        return result.exit_code

    assert run(steady, tmp_path / "steady.json", "--fail-on-alert") == 0
    assert run(shifted, tmp_path / "shifted.json") == 0
    assert run(shifted, tmp_path / "shifted-strict.json", "--fail-on-alert") == 1
    report = json.loads((tmp_path / "shifted-strict.json").read_text(encoding="utf-8"))
    assert report["alerts"] == ["mean4"]
    assert report["current"] == str(shifted) and report["reference"] == str(reference_path)
    assert report["reference_rows"] == reference.height and report["current_rows"] == 2000
    assert not json.loads((tmp_path / "steady.json").read_text(encoding="utf-8"))["drift_detected"]


def test_report_runs_on_the_committed_training_and_test_features(
    tmp_path: Path, config: DriftConfig
) -> None:
    output = tmp_path / "nested" / "report.json"
    report = write_drift_report(
        ROOT / "artifacts/training_features.parquet",
        ROOT / "artifacts/test_features.parquet",
        CONFIG,
        output,
    )
    assert json.loads(output.read_text(encoding="utf-8")) == report
    assert [row["name"] for row in report["features"]] == [*FEATURE_NAMES, "category"]
    assert all(np.isfinite(row["psi"]) and row["psi"] >= 0 for row in report["features"])
    assert report["drift_detected"] == bool(report["alerts"])
    assert report["config"]["numeric_psi_alert"] == config.numeric_psi_alert
