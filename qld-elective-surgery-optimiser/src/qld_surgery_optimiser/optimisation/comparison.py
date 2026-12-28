"""Validate and compare persisted synthetic capacity-allocation scenarios."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from math import isfinite
from pathlib import Path
from typing import Any, cast

from qld_surgery_optimiser.optimisation.constraints import allocation_upper_bound
from qld_surgery_optimiser.optimisation.diagnostics import (
    OptimisationDiagnostics,
    build_optimisation_diagnostics,
)
from qld_surgery_optimiser.optimisation.models import (
    AllocationDecision,
    OptimisationInputRow,
    OptimisationSummary,
    ResourceKind,
    SolverStatus,
)
from qld_surgery_optimiser.optimisation.scenarios import (
    OptimisationScenario,
    load_scenario,
    parse_scenario,
)

FILES = (
    "optimisation_summary.json",
    "optimisation_allocations.csv",
    "optimisation_diagnostics.json",
)

type Key = tuple[str, str]
type Record = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Locations of the generated comparison artefacts."""

    scenario_count: int
    output_directory: Path
    summary_csv: Path
    summary_json: Path
    facility_csv: Path
    service_csv: Path
    report_markdown: Path


@dataclass(frozen=True, slots=True)
class _Run:
    """Validated scenario, allocation decisions and observed inputs."""

    scenario: OptimisationScenario
    config_source: str
    summary: OptimisationSummary
    diagnostics: OptimisationDiagnostics
    inputs: tuple[OptimisationInputRow, ...]


def _mapping(value: object) -> Record:
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return cast(Record, value)


def _records(value: object) -> list[Record]:
    if not isinstance(value, list):
        raise ValueError("Expected a JSON array.")
    return [_mapping(item) for item in value]


def _text(row: Record, key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string.")
    return value


def _count(row: Record, key: str) -> int:
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a non-negative integer.")
    return value


def _kind(row: Record) -> ResourceKind:
    value = _text(row, "resource_kind")
    if value not in ("specialty", "category"):
        raise ValueError(f"Unsupported resource kind: {value}")
    return cast(ResourceKind, value)


def _allocation(row: Record) -> AllocationDecision:
    raw_date = _text(row, "reporting_period")
    period = date.fromisoformat(raw_date)
    if period.isoformat() != raw_date:
        raise ValueError("Reporting period must be a canonical ISO date.")
    return AllocationDecision(
        facility_key=_text(row, "facility_key"),
        facility_name=_text(row, "facility_name"),
        service_key=_text(row, "service_key"),
        service_name=_text(row, "service_name"),
        resource_kind=_kind(row),
        reporting_period=period,
        additional_cases=_count(row, "additional_cases"),
    )


def _read_json(path: Path) -> Record:
    return _mapping(json.loads(path.read_text(encoding="utf-8")))


def _csv_rows(allocations: Sequence[AllocationDecision]) -> list[dict[str, str]]:
    return [
        {key: str(value) for key, value in asdict(allocation).items()}
        for allocation in allocations
    ]


def _row_key(row: Record) -> Key:
    return _text(row, "facility_key"), _text(row, "service_key")


def _load_run(
    path: Path,
    legacy: dict[str, OptimisationScenario],
) -> _Run:
    """Reconstruct a run and independently reconcile its three exports."""
    raw = _read_json(path / FILES[0])
    exported = _read_json(path / FILES[2])
    name = _text(raw, "scenario_name")
    if "scenario_config" in raw:
        scenario = parse_scenario(_mapping(raw["scenario_config"]))
        source = "embedded_snapshot"
    else:
        if name not in legacy:
            raise ValueError(
                f"{name}: missing configuration snapshot. Supply --scenarios-dir "
                "for legacy results or rerun optimisation."
            )
        scenario = legacy[name]
        source = "supplied_legacy_config"

    if scenario.scenario.name != name:
        raise ValueError("Scenario configuration name does not match the summary.")

    status = _text(raw, "status")
    if status not in ("optimal", "feasible"):
        raise ValueError("Comparison requires optimal or feasible solutions.")
    objective = raw.get("objective_value")
    if objective is not None and (
        type(objective) not in (int, float) or not isfinite(objective)
    ):
        raise ValueError("Invalid objective value.")

    allocations = tuple(
        _allocation(row) for row in _records(raw.get("allocations"))
    )
    if not allocations:
        raise ValueError("A scenario must contain at least one allocation row.")
    by_key = {(row.facility_key, row.service_key): row for row in allocations}
    if len(by_key) != len(allocations):
        raise ValueError("Duplicate facility-service allocation.")

    summary = OptimisationSummary(
        scenario_name=name,
        status=cast(SolverStatus, status),
        objective_value=objective,
        total_capacity_available=_count(raw, "total_capacity_available"),
        total_additional_cases=_count(raw, "total_additional_cases"),
        unused_capacity=_count(raw, "unused_capacity"),
        allocations=allocations,
    )
    if summary.total_capacity_available != scenario.capacity.total_additional_cases:
        raise ValueError("Capacity budget does not match scenario configuration.")

    with (path / FILES[1]).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        csv_rows = list(reader)
        expected = _csv_rows(allocations)
        if (
            reader.fieldnames is None
            or len(reader.fieldnames) != len(expected[0])
            or set(reader.fieldnames) != set(expected[0])
            or sorted(csv_rows, key=_row_key) != sorted(expected, key=_row_key)
        ):
            raise ValueError("CSV allocations do not reconcile with summary JSON.")

    inputs: list[OptimisationInputRow] = []
    for item in _records(exported.get("service_diagnostics")):
        key = _row_key(item)
        if key not in by_key:
            raise ValueError("Unexpected facility-service diagnostic.")
        decision = by_key[key]
        row = OptimisationInputRow(
            facility_key=decision.facility_key,
            facility_name=decision.facility_name,
            service_key=decision.service_key,
            service_name=decision.service_name,
            resource_kind=decision.resource_kind,
            reporting_period=decision.reporting_period,
            vol_waiting=_count(item, "vol_waiting"),
            vol_long_waits=_count(item, "vol_long_waits"),
        )
        if decision.additional_cases > allocation_upper_bound(row, scenario=scenario):
            raise ValueError("Allocation exceeds a configured ceiling.")
        inputs.append(row)

    ordered = tuple(sorted(inputs, key=lambda row: (row.facility_key, row.service_key)))
    diagnostics = build_optimisation_diagnostics(
        inputs=ordered,
        summary=summary,
        scenario=scenario,
    )
    # Normalise tuples to JSON arrays before checking every exported metric.
    recomputed = _mapping(json.loads(json.dumps(asdict(diagnostics))))
    actual_rows = sorted(_records(exported.get("service_diagnostics")), key=_row_key)
    exported["service_diagnostics"] = actual_rows
    if any(exported.get(key) != value for key, value in recomputed.items()):
        raise ValueError("Exported diagnostic values do not reconcile with allocations.")

    return _Run(scenario, source, summary, diagnostics, ordered)


def _legacy_configs(directory: Path | None) -> dict[str, OptimisationScenario]:
    """Load explicitly supplied optimisation YAMLs for older outputs."""
    if directory is None:
        return {}
    if not directory.is_dir():
        raise ValueError(f"Scenario configuration directory does not exist: {directory}")

    result: dict[str, OptimisationScenario] = {}
    paths = sorted(directory.glob("optimisation_*.yml"))
    paths += sorted(directory.glob("optimisation_*.yaml"))
    for path in paths:
        scenario = load_scenario(path)
        name = scenario.scenario.name
        if name in result:
            raise ValueError(f"Duplicate scenario configuration: {name}")
        result[name] = scenario
    return result


def _validate_comparability(runs: Sequence[_Run]) -> None:
    """Require identical observed inputs and comparable model constraints."""
    reference = runs[0]
    names: set[str] = set()
    for run in runs:
        name = run.summary.scenario_name
        if name in names:
            raise ValueError(f"Duplicate scenario name: {name}")
        names.add(name)
        if run.inputs != reference.inputs:
            raise ValueError(f"{name}: candidate population, period or demand differs.")
        if (
            run.scenario.capacity != reference.scenario.capacity
            or run.scenario.constraints != reference.scenario.constraints
        ):
            raise ValueError(f"{name}: capacity or constraint assumptions differ.")


def _scenario_metrics(run: _Run) -> Record:
    """Flatten aggregate diagnostics and retain objective provenance."""
    metrics = asdict(run.diagnostics)
    del metrics["service_diagnostics"]
    return {
        "reporting_period": run.inputs[0].reporting_period.isoformat(),
        "resource_kind": run.inputs[0].resource_kind,
        "objective_strategy": run.scenario.objective.strategy,
        "objective_value": run.summary.objective_value,
        "configuration_source": run.config_source,
        **metrics,
    }


def _allocation_tables(runs: Sequence[_Run]) -> tuple[list[Record], list[Record]]:
    """Return wide comparison tables keyed by stable identifiers."""
    services: list[Record] = []
    facilities: dict[str, Record] = {}
    allocations = [
        {(item.facility_key, item.service_key): item.additional_cases
         for item in run.summary.allocations}
        for run in runs
    ]
    columns = [f"cases:{run.summary.scenario_name}" for run in runs]
    for row in runs[0].inputs:
        key = (row.facility_key, row.service_key)
        counts = {
            column: values[key]
            for column, values in zip(columns, allocations, strict=True)
        }
        base = {
            "facility_key": row.facility_key,
            "facility_name": row.facility_name,
        }
        services.append({
            **base,
            "service_key": row.service_key,
            "service_name": row.service_name,
            "vol_waiting": row.vol_waiting,
            "vol_long_waits": row.vol_long_waits,
            **counts,
        })
        facility = facilities.setdefault(row.facility_key, {
            **base,
            "vol_waiting": 0,
            "vol_long_waits": 0,
            **dict.fromkeys(columns, 0),
        })
        facility["vol_waiting"] += row.vol_waiting
        facility["vol_long_waits"] += row.vol_long_waits
        for column, count in counts.items():
            facility[column] += count

    return list(facilities.values()), services


def _write_csv(path: Path, rows: Sequence[Record]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown(metrics: Sequence[Record]) -> str:
    """Generate a concise comparison report with interpretation limits."""
    rows = [
        "# Elective surgery scenario comparison",
        "",
        f"Reporting period: {metrics[0]['reporting_period']}",
        f"Resource kind: {metrics[0]['resource_kind']}",
        "",
        "| Scenario | Status | Cases | Facilities | Facility HHI | "
        "Waiting coverage | Long-wait coverage |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in metrics:
        name = item["scenario_name"].replace("|", "&#124;").replace("\n", " ")
        rows.append(
            f"| {name} | {item['status']} | {item['total_additional_cases']} | "
            f"{item['facilities_receiving_capacity']} | "
            f"{item['facility_allocation_hhi']:.2f} | "
            f"{item['waiting_volume_coverage_ratio']:.2%} | "
            f"{item['long_wait_volume_coverage_ratio']:.2%} |"
        )
    rows.extend([
        "",
        "Coverage represents observed demand at recipient services, "
        "not completed treatments or realised waiting-list reductions.",
        "Capacity assumptions are synthetic. Objective values use different "
        "scales and must not be ranked across strategies.",
        "Feasible results may be suboptimal.",
    ])
    if any(item["configuration_source"] == "supplied_legacy_config" for item in metrics):
        rows.append(
            "Legacy runs use explicitly supplied configurations; historical "
            "configuration provenance cannot be established from their exports."
        )
    return "\n".join(rows) + "\n"


def run_scenario_comparison(
    *,
    results_directory: Path,
    output_directory: Path,
    scenarios_directory: Path | None = None,
) -> ComparisonResult:
    """Validate completed runs and export comparable scenario reports.

    Older runs require explicitly supplied scenario files. New runs carry
    their exact parsed scenario configuration in the summary JSON.
    """
    if not results_directory.is_dir():
        raise ValueError(f"Results directory does not exist: {results_directory}")
    source = results_directory.resolve()
    destination = output_directory.resolve()
    if (
        source == destination
        or source in destination.parents
        or destination in source.parents
    ):
        raise ValueError("Results and output directories must be separate.")

    legacy = _legacy_configs(scenarios_directory)
    runs: list[_Run] = []
    for path in sorted(results_directory.iterdir()):
        if not path.is_dir() or not any((path / name).exists() for name in FILES):
            continue
        try:
            if not all((path / name).is_file() for name in FILES):
                raise ValueError("Incomplete optimisation exports.")
            runs.append(_load_run(path, legacy))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc

    if len(runs) < 2:
        raise ValueError("At least two completed scenarios are required.")
    runs.sort(key=lambda run: run.summary.scenario_name)
    _validate_comparability(runs)
    metrics = [_scenario_metrics(run) for run in runs]
    facilities, services = _allocation_tables(runs)

    output_directory.mkdir(parents=True, exist_ok=True)
    result = ComparisonResult(
        scenario_count=len(runs),
        output_directory=output_directory,
        summary_csv=output_directory / "scenario_comparison.csv",
        summary_json=output_directory / "scenario_comparison.json",
        facility_csv=output_directory / "facility_allocation_comparison.csv",
        service_csv=output_directory / "service_allocation_comparison.csv",
        report_markdown=output_directory / "scenario_comparison.md",
    )
    _write_csv(result.summary_csv, metrics)
    _write_csv(result.facility_csv, facilities)
    _write_csv(result.service_csv, services)
    result.summary_json.write_text(
        json.dumps({
            "scenarios": metrics,
            "configurations": {
                run.summary.scenario_name: asdict(run.scenario) for run in runs
            },
            "synthetic_assumptions": True,
            "coverage_is_not_treatment": True,
            "objective_values_comparable": False,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    result.report_markdown.write_text(_markdown(metrics), encoding="utf-8")
    return result
