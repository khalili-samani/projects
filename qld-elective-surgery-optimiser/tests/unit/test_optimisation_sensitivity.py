"""Test controlled sensitivity experiment design and validation."""

from __future__ import annotations

from dataclasses import replace

import pytest

from qld_surgery_optimiser.optimisation.scenarios import (
    OptimisationScenario,
    parse_scenario,
)
from qld_surgery_optimiser.optimisation.sensitivity import (
    build_sensitivity_experiments,
    parse_integer_list,
)


def _scenario() -> OptimisationScenario:
    """Create a hybrid scenario with independent objective weights."""
    return parse_scenario({
        "scenario": {
            "name": "hybrid",
            "description": "Synthetic testing",
            "resource_kind": "specialty",
            "synthetic_assumptions": True,
            "notes": "Test-only assumptions",
        },
        "capacity": {
            "total_additional_cases": 100,
            "default_max_additional_cases_per_service": 25,
        },
        "objective": {
            "strategy": "hybrid",
            "waiting_weight": 1,
            "long_wait_weight": 2,
            "relative_long_wait_weight": 3,
        },
        "constraints": {
            "enforce_waiting_volume_ceiling": True,
            "enforce_service_capacity_ceiling": True,
        },
        "solver": {
            "max_time_seconds": 10,
            "num_search_workers": 1,
            "random_seed": 0,
        },
    })


def test_hybrid_grid_retains_reference_and_fixed_assumptions() -> None:
    base = _scenario()
    experiments = build_sensitivity_experiments(
        scenarios=[base], capacities=[100, 0], hybrid_long_wait_weights=[1, 4]
    )
    assert len(experiments) == 6
    assert len({item.scenario.scenario.name for item in experiments}) == 6
    assert [
        (
            item.scenario.capacity.total_additional_cases,
            item.scenario.objective.long_wait_weight,
            item.reference_objective,
        )
        for item in experiments
    ] == [
        (0, 1, False),
        (0, 2, True),
        (0, 4, False),
        (100, 1, False),
        (100, 2, True),
        (100, 4, False),
    ]
    assert all(item.scenario.constraints == base.constraints for item in experiments)
    assert all(item.scenario.solver == base.solver for item in experiments)
    assert all(item.scenario.objective.waiting_weight == 1 for item in experiments)
    assert all(item.scenario.objective.relative_long_wait_weight == 3 for item in experiments)
    assert base.capacity.total_additional_cases == 100
    assert base.objective.long_wait_weight == 2


def test_non_hybrid_does_not_receive_weight_variants() -> None:
    base = _scenario()
    other = replace(
        base,
        scenario=replace(base.scenario, name="waiting"),
        objective=replace(
            base.objective, strategy="absolute_waiting",
            long_wait_weight=0, relative_long_wait_weight=0,
        ),
    )
    experiments = build_sensitivity_experiments(
        scenarios=[base, other], capacities=[50, 100], hybrid_long_wait_weights=[2, 4]
    )
    assert len(experiments) == 6
    waiting = [item for item in experiments if item.base_scenario_name == "waiting"]
    assert len(waiting) == 2
    assert all(item.reference_objective for item in waiting)
    assert all(item.scenario.objective == other.objective for item in waiting)


@pytest.mark.parametrize("capacities", [[], [-1], [10, 10], [True]])
def test_rejects_invalid_capacities(capacities: list[int]) -> None:
    with pytest.raises(ValueError, match="Capacities"):
        build_sensitivity_experiments(scenarios=[_scenario()], capacities=capacities)


@pytest.mark.parametrize("value", ["", "1,,2", "1.5", "-1", "1,1"])
def test_integer_list_rejects_malformed_values(value: str) -> None:
    with pytest.raises(ValueError, match="Budgets"):
        parse_integer_list(value, label="Budgets")


def test_integer_list_sorts_budgets() -> None:
    assert parse_integer_list("100, 0, 50", label="Budgets") == (0, 50, 100)


def test_rejects_duplicate_scenario_names() -> None:
    with pytest.raises(ValueError, match="Duplicate scenario names"):
        build_sensitivity_experiments(scenarios=[_scenario(), _scenario()], capacities=[100])


def test_rejects_different_service_capacity_ceiling() -> None:
    base = _scenario()
    other = replace(
        base,
        scenario=replace(base.scenario, name="alternative"),
        capacity=replace(base.capacity, default_max_additional_cases_per_service=50),
    )
    with pytest.raises(ValueError, match="must share"):
        build_sensitivity_experiments(scenarios=[base, other], capacities=[100])


def test_rejects_different_resource_kind() -> None:
    base = _scenario()
    other = replace(
        base,
        scenario=replace(base.scenario, name="category", resource_kind="category"),
    )
    with pytest.raises(ValueError, match="must share"):
        build_sensitivity_experiments(scenarios=[base, other], capacities=[100])
