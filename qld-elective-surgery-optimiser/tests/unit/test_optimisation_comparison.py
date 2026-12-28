"""Tests for comparison validation and reconciliation of persisted results."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from qld_surgery_optimiser.optimisation.comparison import run_scenario_comparison
from qld_surgery_optimiser.optimisation.diagnostics import build_optimisation_diagnostics
from qld_surgery_optimiser.optimisation.models import (
    AllocationDecision,
    OptimisationInputRow,
    OptimisationSummary,
)
from qld_surgery_optimiser.optimisation.scenarios import parse_scenario


def _write_run(
    root: Path,
    name: str,
    *,
    reverse: bool = False,
    period: date = date(2026, 6, 1),
    waiting_delta: int = 0,
) -> Path:
    """Create independently reconciled exports for a synthetic scenario."""
    directory = root / name
    directory.mkdir(parents=True)
    scenario = parse_scenario({
        "scenario": {
            "name": name,
            "description": "Comparison test",
            "notes": "Synthetic assumptions",
            "resource_kind": "specialty",
            "synthetic_assumptions": True,
        },
        "capacity": {
            "total_additional_cases": 5,
            "default_max_additional_cases_per_service": 5,
        },
        "objective": {"waiting_weight": 1, "long_wait_weight": 3},
        "constraints": {
            "enforce_waiting_volume_ceiling": True,
            "enforce_service_capacity_ceiling": True,
        },
        "solver": {"max_time_seconds": 5, "num_search_workers": 1, "random_seed": 0},
    })
    rows = tuple(
        OptimisationInputRow(
            facility_key=key,
            facility_name=key,
            service_key="1",
            service_name="Surgery",
            resource_kind="specialty",
            reporting_period=period,
            vol_waiting=waiting + waiting_delta,
            vol_long_waits=long_waits,
        )
        for key, waiting, long_waits in [("A", 10, 5), ("B", 20, 3)]
    )
    allocations = tuple(
        AllocationDecision(
            facility_key=row.facility_key,
            facility_name=row.facility_name,
            service_key=row.service_key,
            service_name=row.service_name,
            resource_kind=row.resource_kind,
            reporting_period=row.reporting_period,
            additional_cases=5 if (i == 0) != reverse else 0,
        )
        for i, row in enumerate(rows)
    )
    summary = OptimisationSummary(name, "optimal", 10.0, 5, 5, 0, allocations)
    diagnostics = build_optimisation_diagnostics(inputs=rows, summary=summary, scenario=scenario)
    payload = {**asdict(summary), "scenario_config": asdict(scenario)}
    (directory / "optimisation_summary.json").write_text(
        json.dumps(payload, default=str), encoding="utf-8"
    )
    (directory / "optimisation_diagnostics.json").write_text(
        json.dumps(asdict(diagnostics)), encoding="utf-8"
    )
    with (directory / "optimisation_allocations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(allocations[0])))
        writer.writeheader()
        writer.writerows(asdict(item) for item in allocations)
    return directory


@pytest.fixture
def completed_runs(tmp_path: Path) -> Path:
    root = tmp_path / "runs"
    _write_run(root, "baseline")
    _write_run(root, "alternative", reverse=True)
    return root


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_comparison_exports_all_reports(completed_runs: Path, tmp_path: Path) -> None:
    result = run_scenario_comparison(
        results_directory=completed_runs, output_directory=tmp_path / "comparison"
    )
    assert result.scenario_count == 2
    assert len(_read(result.summary_json)["scenarios"]) == 2
    assert _read(result.summary_json)["objective_values_comparable"] is False

    for path in (result.service_csv, result.facility_csv):
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 2
        assert sum(int(row["cases:baseline"]) for row in rows) == 5
        assert sum(int(row["cases:alternative"]) for row in rows) == 5
    assert result.summary_csv.is_file()
    assert "2026-06-01" in result.report_markdown.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("filename", "field", "value"),
    [
        ("optimisation_summary.json", "total_additional_cases", 4),
        ("optimisation_summary.json", "status", "infeasible"),
        ("optimisation_diagnostics.json", "facility_allocation_hhi", 0),
        ("optimisation_diagnostics.json", "total_waiting_volume", 999),
    ],
)
def test_rejects_inconsistent_exports(
    completed_runs: Path, tmp_path: Path, filename: str, field: str, value: object
) -> None:
    path = completed_runs / "baseline" / filename
    payload = _read(path)
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "comparison"
    with pytest.raises(ValueError, match="baseline"):
        run_scenario_comparison(results_directory=completed_runs, output_directory=output)
    assert not output.exists()


def test_rejects_missing_file(completed_runs: Path, tmp_path: Path) -> None:
    (completed_runs / "baseline" / "optimisation_allocations.csv").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )


def test_rejects_csv_mismatch(completed_runs: Path, tmp_path: Path) -> None:
    path = completed_runs / "baseline" / "optimisation_allocations.csv"
    path.write_text(path.read_text(encoding="utf-8").replace(",5\n", ",4\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="CSV allocations"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )


def test_rejects_missing_snapshot_without_configs(completed_runs: Path, tmp_path: Path) -> None:
    path = completed_runs / "baseline" / "optimisation_summary.json"
    payload = _read(path)
    del payload["scenario_config"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing configuration snapshot"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )


def test_rejects_different_constraint_assumptions(
    completed_runs: Path, tmp_path: Path
) -> None:
    path = completed_runs / "baseline" / "optimisation_summary.json"
    payload = _read(path)
    payload["scenario_config"]["capacity"]["default_max_additional_cases_per_service"] = 6
    path.write_text(json.dumps(payload), encoding="utf-8")
    diagnostics_file = completed_runs / "baseline" / "optimisation_diagnostics.json"
    diagnostics = _read(diagnostics_file)
    diagnostics["service_ceiling_binding_count"] = 0
    for item in diagnostics["service_diagnostics"]:
        item["service_ceiling_binding"] = False
    diagnostics_file.write_text(json.dumps(diagnostics), encoding="utf-8")
    with pytest.raises(ValueError, match="constraint assumptions differ"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )


def test_rejects_overlapping_directories(completed_runs: Path) -> None:
    with pytest.raises(ValueError, match="separate"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=completed_runs / "comparison"
        )


@pytest.mark.parametrize(
    ("period", "waiting_delta"),
    [(date(2025, 6, 1), 0), (date(2026, 6, 1), 1)],
)
def test_rejects_different_observed_inputs(
    completed_runs: Path, tmp_path: Path, period: date, waiting_delta: int
) -> None:
    shutil.rmtree(completed_runs / "alternative")
    _write_run(completed_runs, "alternative", period=period, waiting_delta=waiting_delta)
    with pytest.raises(ValueError, match="candidate population, period or demand differs"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )


def test_legacy_configuration_is_disclosed(completed_runs: Path, tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    path = completed_runs / "baseline" / "optimisation_summary.json"
    payload = _read(path)
    snapshot = payload.pop("scenario_config")
    # JSON is valid YAML, so no further dependencies are required.
    (configs / "optimisation_baseline.yml").write_text(
        json.dumps(snapshot), encoding="utf-8"
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = run_scenario_comparison(
        results_directory=completed_runs,
        output_directory=tmp_path / "comparison",
        scenarios_directory=configs,
    )
    rows = _read(result.summary_json)["scenarios"]
    assert {row["configuration_source"] for row in rows} == {
        "embedded_snapshot", "supplied_legacy_config"
    }
    assert "historical configuration provenance" in result.report_markdown.read_text(
        encoding="utf-8"
    )


def test_rejects_duplicate_scenario_names(completed_runs: Path, tmp_path: Path) -> None:
    shutil.copytree(completed_runs / "baseline", completed_runs / "copy")
    with pytest.raises(ValueError, match="Duplicate scenario name"):
        run_scenario_comparison(
            results_directory=completed_runs, output_directory=tmp_path / "comparison"
        )
