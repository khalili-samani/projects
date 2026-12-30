"""Solve and reconcile controlled sensitivity experiments end to end."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from qld_surgery_optimiser.optimisation.sensitivity import run_sensitivity_analysis


def _write_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Create two detailed services with known waiting-list volumes."""
    analytical = tmp_path / "analytical.parquet"
    pd.DataFrame({
        "facility_key": ["A", "B"],
        "facility_name": ["Facility A", "Facility B"],
        "resource_kind": ["specialty", "specialty"],
        "report_month": ["2026-06-01", "2026-06-01"],
        "service_code": ["1", "1"],
        "service_name": ["Surgery", "Surgery"],
        "vol_waiting": [10, 20],
        "vol_long_waits": [5, 2],
    }).to_parquet(analytical, index=False)
    directory = tmp_path / "scenarios"
    directory.mkdir()
    (directory / "optimisation_hybrid.yml").write_text(
        """
scenario:
  name: hybrid_test
  description: Synthetic sensitivity experiment.
  resource_kind: specialty
  synthetic_assumptions: true
  notes: Test assumptions only.
capacity:
  total_additional_cases: 10
  default_max_additional_cases_per_service: 5
objective:
  strategy: hybrid
  waiting_weight: 1
  long_wait_weight: 2
  relative_long_wait_weight: 3
constraints:
  enforce_waiting_volume_ceiling: true
  enforce_service_capacity_ceiling: true
solver:
  max_time_seconds: 5
  num_search_workers: 1
  random_seed: 0
""".strip(),
        encoding="utf-8",
    )
    return analytical, directory


def test_sensitivity_exports_reconciled_results(tmp_path: Path) -> None:
    analytical, configs = _write_inputs(tmp_path)
    result = run_sensitivity_analysis(
        analytical_data_path=analytical,
        scenarios_directory=configs,
        output_directory=tmp_path / "output",
        capacities=[0, 5, 20],
        hybrid_long_wait_weights=[2, 4],
    )
    assert result.experiment_count == 6
    assert result.optimal_count == 6
    assert result.feasible_count == 0

    payload = json.loads(result.summary_json.read_text(encoding="utf-8"))
    assert len(payload["candidate_sha256"]) == 64
    assert payload["reporting_period"] == "2026-06-01"
    assert len(payload["scenario_configurations"]) == 6
    with result.allocations_csv.open(newline="", encoding="utf-8") as stream:
        allocations = list(csv.DictReader(stream))
    assert len(allocations) == 12

    for row in payload["experiments"]:
        budget = row["total_capacity_available"]
        cases = min(budget, 10)
        assert row["total_additional_cases"] == cases
        assert row["unused_capacity"] == budget - cases
        assert row["total_waiting_volume"] == 30
        assert row["total_long_wait_volume"] == 7
        details = [
            item for item in allocations if item["experiment_id"] == row["experiment_id"]
        ]
        assert sum(int(item["additional_cases"]) for item in details) == cases
        expected = (
            sum(
                int(item["additional_cases"]) * float(item["long_wait_share"])
                for item in details
            ) / cases
            if cases else 0
        )
        assert row["allocation_weighted_long_wait_share"] == pytest.approx(expected)
        if not budget:
            assert row["facility_allocation_hhi"] == 0
            assert row["waiting_volume_coverage_ratio"] == 0
            assert row["capacity_utilisation"] == 0
    assert result.summary_csv.is_file()
    assert "not a treatment outcome" in result.report_markdown.read_text(encoding="utf-8")


def test_rejects_invalid_study_before_writing_reports(tmp_path: Path) -> None:
    analytical, configs = _write_inputs(tmp_path)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="Capacities"):
        run_sensitivity_analysis(
            analytical_data_path=analytical,
            scenarios_directory=configs,
            output_directory=output,
            capacities=[-1],
        )
    assert not output.exists()
