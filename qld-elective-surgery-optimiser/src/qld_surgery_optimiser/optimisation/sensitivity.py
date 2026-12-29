"""Controlled capacity and objective-weight sensitivity experiments.

The study holds the observed candidate population and model constraints
constant. Capacity budgets and selected objective weights are synthetic
hypotheses, and the exported metrics describe allocation decisions.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from qld_surgery_optimiser.optimisation.contract import build_optimisation_inputs
from qld_surgery_optimiser.optimisation.diagnostics import build_optimisation_diagnostics
from qld_surgery_optimiser.optimisation.models import OptimisationInputRow
from qld_surgery_optimiser.optimisation.scenarios import OptimisationScenario, load_scenario
from qld_surgery_optimiser.optimisation.solver import solve_capacity_allocation

DEFAULT_CAPACITIES = (0, 50, 100, 200, 500)
DEFAULT_HYBRID_WEIGHTS = (1, 2, 4, 8)

type Record = dict[str, Any]


@dataclass(frozen=True, slots=True)
class SensitivityExperiment:
    """One controlled variation of a configured scenario."""

    base_scenario_name: str
    reference_objective: bool
    scenario: OptimisationScenario


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    """Paths and completion counts for a sensitivity study."""

    experiment_count: int
    optimal_count: int
    feasible_count: int
    summary_csv: Path
    allocations_csv: Path
    summary_json: Path
    report_markdown: Path


def _validate_values(
    values: Sequence[int], *, label: str, allow_empty: bool = False
) -> tuple[int, ...]:
    """Validate distinct non-negative integer experiment values."""
    if not values and not allow_empty:
        raise ValueError(f"{label} must contain at least one value.")
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{label} must contain non-negative integers.")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicate values.")
    return tuple(sorted(values))


def parse_integer_list(value: str, *, label: str) -> tuple[int, ...]:
    """Parse a comma-separated list without silently dropping invalid entries."""
    try:
        parsed = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError(f"{label} must be a comma-separated integer list.") from exc
    return _validate_values(parsed, label=label)


def load_study_scenarios(directory: Path) -> tuple[OptimisationScenario, ...]:
    """Load dedicated optimisation YAML files, excluding generic project configs."""
    if not directory.is_dir():
        raise ValueError(f"Scenario directory does not exist: {directory}")
    paths = sorted(directory.glob("optimisation_*.yml"))
    paths += sorted(directory.glob("optimisation_*.yaml"))
    if not paths:
        raise ValueError("No optimisation scenario YAML files were found.")
    scenarios = tuple(load_scenario(path) for path in paths)
    _validate_scenarios(scenarios)
    return scenarios


def _validate_scenarios(scenarios: Sequence[OptimisationScenario]) -> None:
    """Hold resource kind, service ceilings, constraints and solver settings fixed."""
    if not scenarios:
        raise ValueError("At least one optimisation scenario is required.")
    reference = scenarios[0]
    names = {item.scenario.name for item in scenarios}
    if len(names) != len(scenarios):
        raise ValueError("Duplicate scenario names in sensitivity study.")
    for scenario in scenarios:
        if (
            scenario.scenario.resource_kind != reference.scenario.resource_kind
            or scenario.capacity.default_max_additional_cases_per_service
            != reference.capacity.default_max_additional_cases_per_service
            or scenario.constraints != reference.constraints
            or scenario.solver != reference.solver
        ):
            raise ValueError(
                "Study scenarios must share the resource kind, service capacity ceiling, "
                "constraints and solver settings."
            )


def build_sensitivity_experiments(
    *,
    scenarios: Sequence[OptimisationScenario],
    capacities: Sequence[int],
    hybrid_long_wait_weights: Sequence[int] = DEFAULT_HYBRID_WEIGHTS,
) -> tuple[SensitivityExperiment, ...]:
    """Create a deterministic grid without modifying the source configurations.

    All objectives are evaluated at each requested capacity. For hybrid
    objectives the configured long-wait weight is retained and the supplied
    alternatives are added exactly once. Other weights remain unchanged.
    """
    _validate_scenarios(scenarios)
    budgets = _validate_values(capacities, label="Capacities")
    weights = _validate_values(
        hybrid_long_wait_weights, label="Hybrid long-wait weights", allow_empty=True
    )
    experiments: list[SensitivityExperiment] = []
    for base in sorted(scenarios, key=lambda item: item.scenario.name):
        base_weight = base.objective.long_wait_weight
        study_weights = (
            sorted({base_weight, *weights})
            if base.objective.strategy == "hybrid"
            else [base_weight]
        )
        for budget in budgets:
            for weight in study_weights:
                objective = replace(base.objective, long_wait_weight=weight)
                name = f"{base.scenario.name}__capacity_{budget}__long_wait_weight_{weight}"
                scenario = replace(
                    base,
                    scenario=replace(base.scenario, name=name),
                    capacity=replace(base.capacity, total_additional_cases=budget),
                    objective=objective,
                )
                experiments.append(
                    SensitivityExperiment(base.scenario.name, weight == base_weight, scenario)
                )
    return tuple(experiments)


def _candidate_digest(inputs: Sequence[OptimisationInputRow]) -> str:
    """Fingerprint the exact selected observations using canonical JSON."""
    ordered = sorted(inputs, key=lambda row: (row.facility_key, row.service_key))
    payload = json.dumps(
        [asdict(row) for row in ordered], sort_keys=True, default=str, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _solve_experiment(
    experiment: SensitivityExperiment, inputs: Sequence[OptimisationInputRow]
) -> tuple[Record, list[Record]]:
    """Solve one experiment and derive comparable allocation diagnostics."""
    scenario = experiment.scenario
    result = solve_capacity_allocation(inputs=inputs, scenario=scenario)
    if result.status not in ("optimal", "feasible"):
        raise ValueError(f"Experiment {result.scenario_name} failed: {result.status}")
    diagnostics = build_optimisation_diagnostics(
        inputs=inputs, summary=result, scenario=scenario
    )
    metrics = asdict(diagnostics)
    del metrics["service_diagnostics"]
    details = diagnostics.service_diagnostics
    allocated = result.total_additional_cases

    # This exposure metric is weighted by allocated cases, unlike demand
    # coverage, which includes the entire demand of each receiving service.
    weighted_share = (
        sum(item.additional_cases * item.long_wait_share for item in details) / allocated
        if allocated
        else 0.0
    )
    row = {
        "experiment_id": result.scenario_name,
        "base_scenario_name": experiment.base_scenario_name,
        "objective_strategy": scenario.objective.strategy,
        "reference_objective": experiment.reference_objective,
        "waiting_weight": scenario.objective.waiting_weight,
        "long_wait_weight": scenario.objective.long_wait_weight,
        "relative_long_wait_weight": scenario.objective.relative_long_wait_weight,
        "reporting_period": inputs[0].reporting_period.isoformat(),
        "resource_kind": inputs[0].resource_kind,
        "objective_value": result.objective_value,
        "allocation_weighted_long_wait_share": weighted_share,
        **metrics,
    }
    allocations = [
        {
            "experiment_id": result.scenario_name,
            "base_scenario_name": experiment.base_scenario_name,
            "capacity_budget": scenario.capacity.total_additional_cases,
            "long_wait_weight": scenario.objective.long_wait_weight,
            **asdict(item),
        }
        for item in details
    ]
    return row, allocations


def _write_csv(path: Path, rows: Sequence[Record]) -> None:
    """Persist deterministic CSV records."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, rows: Sequence[Record], digest: str) -> None:
    """Summarise the reference and alternative objectives with consistent metrics."""
    lines = [
        "# Elective surgery sensitivity analysis",
        "",
        f"Reporting period: {rows[0]['reporting_period']}",
        f"Resource kind: {rows[0]['resource_kind']}",
        f"Eligible facility-service observations: {rows[0]['services_considered']}",
        f"Candidate SHA-256: `{digest}`",
        "",
        "| Scenario | Budget | Long-wait weight | Reference weights | Status | "
        "Allocated | Facilities | Facility HHI | Waiting coverage | Long-wait coverage | "
        "Allocation-weighted long-wait share |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        name = row["base_scenario_name"].replace("|", "&#124;").replace("\n", " ")
        reference = "Yes" if row["reference_objective"] else "No"
        lines.append(
            f"| {name} | {row['total_capacity_available']} | {row['long_wait_weight']} | "
            f"{reference} | {row['status']} | {row['total_additional_cases']} | "
            f"{row['facilities_receiving_capacity']} | {row['facility_allocation_hhi']:.2f} | "
            f"{row['waiting_volume_coverage_ratio']:.2%} | "
            f"{row['long_wait_volume_coverage_ratio']:.2%} | "
            f"{row['allocation_weighted_long_wait_share']:.2%} |"
        )
    lines.extend([
        "",
        "All capacity budgets and objective weights are synthetic assumptions.",
        "Coverage is observed demand at recipient services. It is not a treatment outcome.",
        "Allocation-weighted long-wait share is the average observed service-level "
        "long-wait proportion weighted by allocated cases, not a predicted patient outcome.",
        "Zero-allocation share and concentration metrics use zero by convention.",
        "Objective values must not be ranked across differently weighted objectives.",
        "Feasible solutions may be suboptimal; equally optimal allocations can differ.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_sensitivity_analysis(
    *,
    analytical_data_path: Path,
    scenarios_directory: Path,
    output_directory: Path,
    capacities: Sequence[int] = DEFAULT_CAPACITIES,
    hybrid_long_wait_weights: Sequence[int] = DEFAULT_HYBRID_WEIGHTS,
    reporting_period: date | None = None,
) -> SensitivityResult:
    """Run a controlled sensitivity study and export self-contained results.

    Failed or non-allocatable solver results abort the study before reports
    are written. A feasible result is retained with its status explicitly
    recorded. Every experiment uses the same selected analytical observations.
    """
    if not analytical_data_path.is_file():
        raise FileNotFoundError(f"Analytical data file does not exist: {analytical_data_path}")
    scenarios = load_study_scenarios(scenarios_directory)
    experiments = build_sensitivity_experiments(
        scenarios=scenarios,
        capacities=capacities,
        hybrid_long_wait_weights=hybrid_long_wait_weights,
    )
    inputs = build_optimisation_inputs(
        pd.read_parquet(analytical_data_path),
        resource_kind=scenarios[0].scenario.resource_kind,
        reporting_period=reporting_period,
    )
    digest = _candidate_digest(inputs)
    rows: list[Record] = []
    allocations: list[Record] = []
    for experiment in experiments:
        row, details = _solve_experiment(experiment, inputs)
        rows.append(row)
        allocations.extend(details)

    output_directory.mkdir(parents=True, exist_ok=True)
    result = SensitivityResult(
        experiment_count=len(rows),
        optimal_count=sum(row["status"] == "optimal" for row in rows),
        feasible_count=sum(row["status"] == "feasible" for row in rows),
        summary_csv=output_directory / "sensitivity_experiments.csv",
        allocations_csv=output_directory / "sensitivity_allocations.csv",
        summary_json=output_directory / "sensitivity_summary.json",
        report_markdown=output_directory / "sensitivity_report.md",
    )
    _write_csv(result.summary_csv, rows)
    _write_csv(result.allocations_csv, allocations)
    result.summary_json.write_text(
        json.dumps(
            {
                "candidate_sha256": digest,
                "reporting_period": inputs[0].reporting_period.isoformat(),
                "resource_kind": inputs[0].resource_kind,
                "synthetic_assumptions": True,
                "coverage_is_not_treatment": True,
                "objective_values_comparable_across_strategies": False,
                "experiments": rows,
                "scenario_configurations": {
                    item.scenario.scenario.name: asdict(item.scenario)
                    for item in experiments
                },
            },
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    _write_report(result.report_markdown, rows, digest)
    return result
