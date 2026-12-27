
"""Regression tests for configurable optimisation objective strategies."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from qld_surgery_optimiser.optimisation.models import (
    OptimisationInputRow,
)
from qld_surgery_optimiser.optimisation.objective import (
    ObjectiveNormalisation,
    build_objective_coefficients,
    build_objective_normalisation,
    objective_coefficient,
    objective_components,
    scaled_absolute_long_waits,
    scaled_absolute_waiting,
)
from qld_surgery_optimiser.optimisation.scenarios import (
    ObjectiveConfig,
    ObjectiveStrategy,
    OptimisationScenario,
    load_scenario,
    parse_scenario,
)
from qld_surgery_optimiser.optimisation.solver import (
    solve_capacity_allocation,
)

REPORTING_PERIOD = date(2025, 6, 1)


def _scenario_data() -> dict[str, Any]:
    """Return a backwards-compatible baseline configuration."""
    return {
        "scenario": {
            "name": "strategy_test",
            "description": (
                "Synthetic objective strategy regression scenario."
            ),
            "resource_kind": "specialty",
            "synthetic_assumptions": True,
            "notes": "All capacity assumptions are synthetic.",
        },
        "capacity": {
            "total_additional_cases": 10,
            "default_max_additional_cases_per_service": 10,
        },
        "objective": {
            "waiting_weight": 1,
            "long_wait_weight": 3,
        },
        "constraints": {
            "enforce_waiting_volume_ceiling": True,
            "enforce_service_capacity_ceiling": True,
        },
        "solver": {
            "max_time_seconds": 5,
            "num_search_workers": 1,
            "random_seed": 0,
        },
    }


def _scenario(
    *,
    strategy: ObjectiveStrategy = "baseline_recovery",
    waiting_weight: int = 1,
    long_wait_weight: int = 3,
    relative_long_wait_weight: int = 0,
) -> OptimisationScenario:
    """Return a validated strategy-specific scenario."""
    data = _scenario_data()

    data["objective"] = {
        "strategy": strategy,
        "waiting_weight": waiting_weight,
        "long_wait_weight": long_wait_weight,
        "relative_long_wait_weight": relative_long_wait_weight,
    }

    return parse_scenario(data)


def _row(
    *,
    facility_key: str,
    waiting: int,
    long_waits: int,
    service_key: str = "GS",
) -> OptimisationInputRow:
    """Build one synthetic detailed optimisation observation."""
    return OptimisationInputRow(
        facility_key=facility_key,
        facility_name=f"Facility {facility_key}",
        service_key=service_key,
        service_name=f"Service {service_key}",
        resource_kind="specialty",
        reporting_period=REPORTING_PERIOD,
        vol_waiting=waiting,
        vol_long_waits=long_waits,
    )


def _inputs() -> list[OptimisationInputRow]:
    """Return observations with contrasting demand profiles."""
    return [
        _row(
            facility_key="A",
            waiting=1000,
            long_waits=200,
        ),
        _row(
            facility_key="B",
            waiting=50,
            long_waits=40,
        ),
        _row(
            facility_key="C",
            waiting=600,
            long_waits=180,
        ),
    ]


def test_legacy_scenario_defaults_to_baseline_strategy() -> None:
    """Existing YAML configurations must retain baseline behaviour."""
    scenario = parse_scenario(
        _scenario_data()
    )

    assert scenario.objective.strategy == "baseline_recovery"
    assert scenario.objective.waiting_weight == 1
    assert scenario.objective.long_wait_weight == 3
    assert scenario.objective.relative_long_wait_weight == 0


def test_legacy_objective_constructor_remains_compatible() -> None:
    """Existing direct ObjectiveConfig construction must remain valid."""
    objective = ObjectiveConfig(
        waiting_weight=1,
        long_wait_weight=3,
    )

    assert objective.strategy == "baseline_recovery"
    assert objective.relative_long_wait_weight == 0


def test_rejects_unsupported_objective_strategy() -> None:
    """Unrecognised objective strategies must fail validation."""
    data = _scenario_data()

    data["objective"]["strategy"] = "unsupported"

    with pytest.raises(
        ValueError,
        match="Unsupported objective strategy",
    ):
        parse_scenario(data)


def test_rejects_unknown_objective_field() -> None:
    """Misspelled objective settings must not be silently ignored."""
    data = _scenario_data()

    data["objective"]["relative_weight"] = 3

    with pytest.raises(
        ValueError,
        match="Unsupported objective configuration field",
    ):
        parse_scenario(data)


def test_normalises_strategy_name() -> None:
    """Strategy configuration should tolerate case and whitespace."""
    data = _scenario_data()

    data["objective"]["strategy"] = (
        "  BASELINE_RECOVERY  "
    )

    scenario = parse_scenario(data)

    assert scenario.objective.strategy == "baseline_recovery"


@pytest.mark.parametrize(
    "invalid_weight",
    [
        -1,
        True,
        1.5,
        "3",
        None,
    ],
)
def test_rejects_invalid_relative_long_wait_weights(
    invalid_weight: object,
) -> None:
    """Hybrid weights must be non-negative integers."""
    data = _scenario_data()

    data["objective"]["strategy"] = "hybrid"

    data["objective"][
        "relative_long_wait_weight"
    ] = invalid_weight

    with pytest.raises(
        ValueError,
        match="relative_long_wait_weight",
    ):
        parse_scenario(data)


def test_rejects_all_zero_hybrid_weights() -> None:
    """The hybrid strategy requires at least one active term."""
    with pytest.raises(
        ValueError,
        match="At least one objective weight",
    ):
        _scenario(
            strategy="hybrid",
            waiting_weight=0,
            long_wait_weight=0,
            relative_long_wait_weight=0,
        )


def test_rejects_relative_weight_for_baseline_strategy() -> None:
    """The legacy baseline must not silently ignore extra weights."""
    with pytest.raises(
        ValueError,
        match="relative_long_wait_weight must be zero",
    ):
        _scenario(
            strategy="baseline_recovery",
            waiting_weight=1,
            long_wait_weight=3,
            relative_long_wait_weight=2,
        )


def test_absolute_waiting_rejects_inactive_weights() -> None:
    """An absolute waiting objective must use its intended weight."""
    with pytest.raises(
        ValueError,
        match="Only waiting_weight may be positive",
    ):
        _scenario(
            strategy="absolute_waiting",
            waiting_weight=1,
            long_wait_weight=3,
        )


def test_absolute_long_waits_rejects_inactive_weights() -> None:
    """An absolute long-wait objective must use its intended weight."""
    with pytest.raises(
        ValueError,
        match="Only long_wait_weight may be positive",
    ):
        _scenario(
            strategy="absolute_long_waits",
            waiting_weight=1,
            long_wait_weight=3,
        )


def test_absolute_waiting_requires_active_waiting_weight() -> None:
    """The selected absolute waiting term must have a positive weight."""
    with pytest.raises(
        ValueError,
        match="waiting_weight must be greater than zero",
    ):
        _scenario(
            strategy="absolute_waiting",
            waiting_weight=0,
            long_wait_weight=1,
        )


def test_absolute_long_waits_requires_active_long_wait_weight() -> None:
    """The selected long-wait term must have a positive weight."""
    with pytest.raises(
        ValueError,
        match="long_wait_weight must be greater than zero",
    ):
        _scenario(
            strategy="absolute_long_waits",
            waiting_weight=1,
            long_wait_weight=0,
        )


@pytest.mark.parametrize(
    "invalid_time",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_rejects_nonfinite_solver_time(
    invalid_time: float,
) -> None:
    """Non-finite solver time limits must fail explicitly."""
    data = _scenario_data()

    data["solver"][
        "max_time_seconds"
    ] = invalid_time

    with pytest.raises(
        ValueError,
        match="must be finite",
    ):
        parse_scenario(data)


def test_builds_population_normalisation_references() -> None:
    """Normalisation references must use the full candidate population."""
    normalisation = build_objective_normalisation(
        _inputs()
    )

    assert normalisation.max_waiting_volume == 1000
    assert normalisation.max_long_wait_volume == 200


def test_normalisation_handles_empty_population() -> None:
    """An empty candidate population should have zero references."""
    normalisation = build_objective_normalisation(
        []
    )

    assert normalisation.max_waiting_volume == 0
    assert normalisation.max_long_wait_volume == 0


def test_scaled_absolute_waiting_uses_population_maximum() -> None:
    """Absolute waiting scores should be consistently normalised."""
    rows = _inputs()

    normalisation = build_objective_normalisation(
        rows
    )

    scores = [
        scaled_absolute_waiting(
            row,
            normalisation=normalisation,
        )
        for row in rows
    ]

    assert scores == [
        1000,
        50,
        600,
    ]


def test_scaled_absolute_long_waits_uses_population_maximum() -> None:
    """Absolute long-wait scores should use the shared maximum."""
    rows = _inputs()

    normalisation = build_objective_normalisation(
        rows
    )

    scores = [
        scaled_absolute_long_waits(
            row,
            normalisation=normalisation,
        )
        for row in rows
    ]

    assert scores == [
        1000,
        200,
        900,
    ]


def test_absolute_scores_handle_zero_reference_volumes() -> None:
    """Zero-demand observations must not cause division by zero."""
    row = _row(
        facility_key="A",
        waiting=0,
        long_waits=0,
    )

    normalisation = build_objective_normalisation(
        [row]
    )

    assert scaled_absolute_waiting(
        row,
        normalisation=normalisation,
    ) == 0

    assert scaled_absolute_long_waits(
        row,
        normalisation=normalisation,
    ) == 0


def test_rejects_inconsistent_normalisation_references() -> None:
    """Population references must cover the scored observation."""
    row = _row(
        facility_key="A",
        waiting=100,
        long_waits=20,
    )

    normalisation = ObjectiveNormalisation(
        max_waiting_volume=50,
        max_long_wait_volume=20,
    )

    with pytest.raises(
        ValueError,
        match="numerator must not exceed",
    ):
        scaled_absolute_waiting(
            row,
            normalisation=normalisation,
        )


def test_rejects_negative_normalisation_reference() -> None:
    """Population normalisation references cannot be negative."""
    with pytest.raises(
        ValueError,
        match="max_waiting_volume must not be negative",
    ):
        ObjectiveNormalisation(
            max_waiting_volume=-1,
            max_long_wait_volume=0,
        )


def test_rejects_long_wait_reference_above_waiting_reference() -> None:
    """Reference populations must respect observed volume invariants."""
    with pytest.raises(
        ValueError,
        match="max_long_wait_volume must not exceed",
    ):
        ObjectiveNormalisation(
            max_waiting_volume=10,
            max_long_wait_volume=20,
        )


def test_absolute_strategy_requires_population_references() -> None:
    """Individual scoring must not silently normalise against itself."""
    row = _inputs()[0]

    scenario = _scenario(
        strategy="absolute_waiting",
        waiting_weight=1,
        long_wait_weight=0,
    )

    with pytest.raises(
        ValueError,
        match="Population-level objective normalisation is required",
    ):
        objective_coefficient(
            row,
            scenario=scenario,
        )


def test_baseline_coefficients_remain_unchanged() -> None:
    """The original scoring formula must remain backwards compatible."""
    coefficients = build_objective_coefficients(
        _inputs(),
        scenario=_scenario(),
    )

    assert coefficients == {
        ("A", "GS"): 1600,
        ("B", "GS"): 3400,
        ("C", "GS"): 1900,
    }


def test_absolute_waiting_coefficients() -> None:
    """Absolute waiting should prioritise larger waiting populations."""
    scenario = _scenario(
        strategy="absolute_waiting",
        waiting_weight=1,
        long_wait_weight=0,
    )

    coefficients = build_objective_coefficients(
        _inputs(),
        scenario=scenario,
    )

    assert coefficients == {
        ("A", "GS"): 1000,
        ("B", "GS"): 50,
        ("C", "GS"): 600,
    }


def test_absolute_long_wait_coefficients() -> None:
    """Absolute long-wait priority should reflect long-wait counts."""
    scenario = _scenario(
        strategy="absolute_long_waits",
        waiting_weight=0,
        long_wait_weight=1,
    )

    coefficients = build_objective_coefficients(
        _inputs(),
        scenario=scenario,
    )

    assert coefficients == {
        ("A", "GS"): 1000,
        ("B", "GS"): 200,
        ("C", "GS"): 900,
    }


def test_hybrid_coefficients_combine_all_three_signals() -> None:
    """Hybrid coefficients must combine the configured demand signals."""
    scenario = _scenario(
        strategy="hybrid",
        waiting_weight=1,
        long_wait_weight=2,
        relative_long_wait_weight=3,
    )

    coefficients = build_objective_coefficients(
        _inputs(),
        scenario=scenario,
    )

    assert coefficients == {
        ("A", "GS"): 3600,
        ("B", "GS"): 2850,
        ("C", "GS"): 3300,
    }


def test_objective_components_reconcile_to_coefficient() -> None:
    """Weighted components must exactly reconcile to their total."""
    rows = _inputs()

    scenario = _scenario(
        strategy="hybrid",
        waiting_weight=1,
        long_wait_weight=2,
        relative_long_wait_weight=3,
    )

    normalisation = build_objective_normalisation(
        rows
    )

    components = objective_components(
        rows[0],
        scenario=scenario,
        normalisation=normalisation,
    )

    assert components.recovery_component == 0
    assert components.absolute_waiting_component == 1000
    assert components.absolute_long_wait_component == 2000
    assert components.relative_long_wait_component == 600
    assert components.total == 3600

    assert components.total == objective_coefficient(
        rows[0],
        scenario=scenario,
        normalisation=normalisation,
    )


def test_baseline_objective_components() -> None:
    """Legacy coefficients should expose their two original terms."""
    components = objective_components(
        _inputs()[0],
        scenario=_scenario(),
    )

    assert components.recovery_component == 1000
    assert components.absolute_waiting_component == 0
    assert components.absolute_long_wait_component == 0
    assert components.relative_long_wait_component == 600
    assert components.total == 1600


def test_coefficients_are_independent_of_input_order() -> None:
    """Reordering the population must not change its scores."""
    rows = _inputs()

    scenario = _scenario(
        strategy="hybrid",
        waiting_weight=1,
        long_wait_weight=2,
        relative_long_wait_weight=3,
    )

    forward = build_objective_coefficients(
        rows,
        scenario=scenario,
    )

    backward = build_objective_coefficients(
        list(reversed(rows)),
        scenario=scenario,
    )

    assert forward == backward


def test_hybrid_rejects_duplicate_allocation_keys() -> None:
    """All objective strategies must preserve unique allocation grain."""
    row = _inputs()[0]

    scenario = _scenario(
        strategy="hybrid",
        waiting_weight=1,
        long_wait_weight=2,
        relative_long_wait_weight=3,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate optimisation key",
    ):
        build_objective_coefficients(
            [row, row],
            scenario=scenario,
        )


@pytest.mark.parametrize(
    (
        "strategy",
        "waiting_weight",
        "long_wait_weight",
        "relative_weight",
        "expected_facility",
        "expected_objective",
    ),
    [
        (
            "baseline_recovery",
            1,
            3,
            0,
            "B",
            34000,
        ),
        (
            "absolute_waiting",
            1,
            0,
            0,
            "A",
            10000,
        ),
        (
            "absolute_long_waits",
            0,
            1,
            0,
            "A",
            10000,
        ),
        (
            "hybrid",
            1,
            2,
            3,
            "A",
            36000,
        ),
    ],
)
def test_solver_uses_selected_objective_strategy(
    strategy: ObjectiveStrategy,
    waiting_weight: int,
    long_wait_weight: int,
    relative_weight: int,
    expected_facility: str,
    expected_objective: int,
) -> None:
    """The existing solver must honour each configured strategy."""
    scenario = _scenario(
        strategy=strategy,
        waiting_weight=waiting_weight,
        long_wait_weight=long_wait_weight,
        relative_long_wait_weight=relative_weight,
    )

    result = solve_capacity_allocation(
        inputs=_inputs(),
        scenario=scenario,
    )

    assert result.status == "optimal"
    assert result.total_additional_cases == 10
    assert result.unused_capacity == 0
    assert result.objective_value == expected_objective

    positive = [
        allocation
        for allocation in result.allocations
        if allocation.additional_cases > 0
    ]

    assert len(positive) == 1
    assert positive[0].facility_key == expected_facility
    assert positive[0].additional_cases == 10


def test_hybrid_solver_preserves_service_capacity_ceiling() -> None:
    """Alternative objectives must not bypass allocation constraints."""
    scenario = _scenario(
        strategy="hybrid",
        waiting_weight=1,
        long_wait_weight=2,
        relative_long_wait_weight=3,
    )

    scenario = replace(
        scenario,
        capacity=replace(
            scenario.capacity,
            default_max_additional_cases_per_service=4,
        ),
    )

    result = solve_capacity_allocation(
        inputs=_inputs(),
        scenario=scenario,
    )

    assert result.status == "optimal"
    assert result.total_additional_cases == 10

    allocations = {
        allocation.facility_key: allocation.additional_cases
        for allocation in result.allocations
    }

    assert allocations == {
        "A": 4,
        "B": 2,
        "C": 4,
    }


def test_absolute_strategy_preserves_waiting_ceiling() -> None:
    """Absolute scoring must respect the observed waiting volume."""
    scenario = _scenario(
        strategy="absolute_long_waits",
        waiting_weight=0,
        long_wait_weight=1,
    )

    inputs = [
        _row(
            facility_key="A",
            waiting=3,
            long_waits=3,
        ),
        _row(
            facility_key="B",
            waiting=20,
            long_waits=1,
        ),
    ]

    result = solve_capacity_allocation(
        inputs=inputs,
        scenario=scenario,
    )

    assert result.status == "optimal"

    allocations = {
        allocation.facility_key: allocation.additional_cases
        for allocation in result.allocations
    }

    assert allocations == {
        "A": 3,
        "B": 7,
    }


def test_absolute_long_wait_strategy_handles_zero_long_waits() -> None:
    """A zero-signal population should remain mathematically valid."""
    scenario = _scenario(
        strategy="absolute_long_waits",
        waiting_weight=0,
        long_wait_weight=1,
    )

    inputs = [
        _row(
            facility_key="A",
            waiting=100,
            long_waits=0,
        ),
        _row(
            facility_key="B",
            waiting=50,
            long_waits=0,
        ),
    ]

    coefficients = build_objective_coefficients(
        inputs,
        scenario=scenario,
    )

    assert coefficients == {
        ("A", "GS"): 0,
        ("B", "GS"): 0,
    }

    result = solve_capacity_allocation(
        inputs=inputs,
        scenario=scenario,
    )

    assert result.status == "optimal"
    assert result.objective_value == 0.0

    # The objective is indifferent between feasible allocations
    # when every coefficient is zero. Full utilisation is not
    # required by the current mathematical model.
    assert result.total_additional_cases <= 10


@pytest.mark.parametrize(
    ("filename", "expected_strategy"),
    [
        (
            "optimisation_absolute_waiting.yml",
            "absolute_waiting",
        ),
        (
            "optimisation_absolute_long_waits.yml",
            "absolute_long_waits",
        ),
        (
            "optimisation_hybrid.yml",
            "hybrid",
        ),
    ],
)
def test_loads_repository_strategy_scenarios(
    filename: str,
    expected_strategy: ObjectiveStrategy,
) -> None:
    """Committed alternative scenarios must load successfully."""
    scenario_path = (
        Path(__file__).parents[2]
        / "configs"
        / "scenarios"
        / filename
    )

    scenario = load_scenario(
        scenario_path
    )

    assert scenario.objective.strategy == expected_strategy
    assert scenario.scenario.synthetic_assumptions is True
    assert scenario.scenario.resource_kind == "specialty"
    assert scenario.capacity.total_additional_cases == 100
    assert (
        scenario.capacity
        .default_max_additional_cases_per_service
    ) == 25


def test_verified_baseline_objective_regression() -> None:
    """The six documented baseline allocations retain their score."""
    scenario = _scenario()

    inputs = [
        _row(
            facility_key="rockhampton",
            service_key="ENT",
            waiting=444,
            long_waits=352,
        ),
        _row(
            facility_key="rockhampton",
            service_key="GS",
            waiting=406,
            long_waits=190,
        ),
        _row(
            facility_key="townsville",
            service_key="ENT",
            waiting=463,
            long_waits=227,
        ),
        _row(
            facility_key="townsville",
            service_key="CTS",
            waiting=60,
            long_waits=24,
        ),
        _row(
            facility_key="weipa",
            service_key="GYN",
            waiting=2,
            long_waits=1,
        ),
        _row(
            facility_key="hervey-bay",
            service_key="URO",
            waiting=1,
            long_waits=1,
        ),
    ]

    coefficients = build_objective_coefficients(
        inputs,
        scenario=scenario,
    )

    allocations = {
        ("rockhampton", "ENT"): 25,
        ("rockhampton", "GS"): 25,
        ("townsville", "ENT"): 25,
        ("townsville", "CTS"): 22,
        ("weipa", "GYN"): 2,
        ("hervey-bay", "URO"): 1,
    }

    objective_value = sum(
        coefficients[key] * allocation
        for key, allocation in allocations.items()
    )

    assert sum(allocations.values()) == 100
    assert objective_value == 263575