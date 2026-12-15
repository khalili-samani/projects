
"""Objective construction for elective surgery capacity optimisation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ortools.sat.python import cp_model

from qld_surgery_optimiser.optimisation.constraints import (
    AllocationKey,
    allocation_key,
)
from qld_surgery_optimiser.optimisation.models import (
    OptimisationInputRow,
)
from qld_surgery_optimiser.optimisation.scenarios import (
    OptimisationScenario,
)

type ObjectiveCoefficients = Mapping[
    AllocationKey,
    int,
]

LONG_WAIT_SHARE_SCALE = 1000

OBJECTIVE_SCORE_SCALE = LONG_WAIT_SHARE_SCALE


@dataclass(frozen=True, slots=True)
class ObjectiveNormalisation:
    """Candidate-population reference volumes for objective scoring."""

    max_waiting_volume: int
    max_long_wait_volume: int

    def __post_init__(self) -> None:
        """Validate normalisation reference values."""
        if self.max_waiting_volume < 0:
            raise ValueError(
                "max_waiting_volume must not be negative."
            )

        if self.max_long_wait_volume < 0:
            raise ValueError(
                "max_long_wait_volume must not be negative."
            )

        if (
            self.max_long_wait_volume
            > self.max_waiting_volume
        ):
            raise ValueError(
                "max_long_wait_volume must not exceed "
                "max_waiting_volume."
            )


@dataclass(frozen=True, slots=True)
class ObjectiveComponents:
    """Weighted integer components of one allocation coefficient."""

    recovery_component: int = 0
    absolute_waiting_component: int = 0
    absolute_long_wait_component: int = 0
    relative_long_wait_component: int = 0

    @property
    def total(self) -> int:
        """Return the combined objective coefficient."""
        return (
            self.recovery_component
            + self.absolute_waiting_component
            + self.absolute_long_wait_component
            + self.relative_long_wait_component
        )


def build_objective_normalisation(
    inputs: Sequence[OptimisationInputRow],
) -> ObjectiveNormalisation:
    """Derive reference volumes from the complete candidate population.

    References are based only on optimisation-eligible observations
    from the selected reporting period and resource family.
    """
    return ObjectiveNormalisation(
        max_waiting_volume=max(
            (
                row.vol_waiting
                for row in inputs
            ),
            default=0,
        ),
        max_long_wait_volume=max(
            (
                row.vol_long_waits
                for row in inputs
            ),
            default=0,
        ),
    )


def build_objective_coefficients(
    inputs: Sequence[OptimisationInputRow],
    *,
    scenario: OptimisationScenario,
) -> dict[AllocationKey, int]:
    """Build integer objective coefficients for all candidate rows.

    The same population-level normalisation references are used
    for every candidate in a scenario.

    The baseline strategy preserves the original scoring formula.
    Absolute and hybrid strategies use normalised demand measures.
    """
    normalisation = build_objective_normalisation(
        inputs
    )

    coefficients: dict[
        AllocationKey,
        int,
    ] = {}

    for row in inputs:
        key = allocation_key(row)

        if key in coefficients:
            raise ValueError(
                "Duplicate optimisation key encountered while "
                "building objective coefficients: "
                f"{key[0]} / {key[1]}."
            )

        coefficients[key] = objective_coefficient(
            row,
            scenario=scenario,
            normalisation=normalisation,
        )

    return coefficients


def objective_coefficient(
    row: OptimisationInputRow,
    *,
    scenario: OptimisationScenario,
    normalisation: ObjectiveNormalisation | None = None,
) -> int:
    """Return the weighted integer benefit of one allocated case.

    The baseline strategy does not require population-level references.

    Absolute and hybrid strategies require explicit references
    derived from the complete eligible candidate population.
    """
    components = objective_components(
        row,
        scenario=scenario,
        normalisation=normalisation,
    )

    return components.total


def objective_components(
    row: OptimisationInputRow,
    *,
    scenario: OptimisationScenario,
    normalisation: ObjectiveNormalisation | None = None,
) -> ObjectiveComponents:
    """Return the individual weighted objective components.

    This interface supports explainable objective diagnostics without
    duplicating scoring logic outside the objective module.
    """
    objective = scenario.objective

    relative_score = scaled_long_wait_share(
        row
    )

    if objective.strategy == "baseline_recovery":
        return ObjectiveComponents(
            recovery_component=(
                objective.waiting_weight
                * OBJECTIVE_SCORE_SCALE
            ),
            relative_long_wait_component=(
                objective.long_wait_weight
                * relative_score
            ),
        )

    if normalisation is None:
        raise ValueError(
            "Population-level objective normalisation is required "
            f"for strategy {objective.strategy!r}."
        )

    waiting_score = scaled_absolute_waiting(
        row,
        normalisation=normalisation,
    )

    long_wait_score = scaled_absolute_long_waits(
        row,
        normalisation=normalisation,
    )

    if objective.strategy == "absolute_waiting":
        return ObjectiveComponents(
            absolute_waiting_component=(
                objective.waiting_weight
                * waiting_score
            ),
        )

    if objective.strategy == "absolute_long_waits":
        return ObjectiveComponents(
            absolute_long_wait_component=(
                objective.long_wait_weight
                * long_wait_score
            ),
        )

    if objective.strategy == "hybrid":
        return ObjectiveComponents(
            absolute_waiting_component=(
                objective.waiting_weight
                * waiting_score
            ),
            absolute_long_wait_component=(
                objective.long_wait_weight
                * long_wait_score
            ),
            relative_long_wait_component=(
                objective.relative_long_wait_weight
                * relative_score
            ),
        )

    raise ValueError(
        "Unsupported objective strategy: "
        f"{objective.strategy!r}."
    )


def scaled_long_wait_share(
    row: OptimisationInputRow,
) -> int:
    """Return deterministic integer-scaled relative long-wait burden."""
    return _scaled_ratio(
        numerator=row.vol_long_waits,
        denominator=row.vol_waiting,
    )


def scaled_absolute_waiting(
    row: OptimisationInputRow,
    *,
    normalisation: ObjectiveNormalisation,
) -> int:
    """Return waiting volume relative to the population maximum."""
    return _scaled_ratio(
        numerator=row.vol_waiting,
        denominator=(
            normalisation.max_waiting_volume
        ),
    )


def scaled_absolute_long_waits(
    row: OptimisationInputRow,
    *,
    normalisation: ObjectiveNormalisation,
) -> int:
    """Return long-wait volume relative to the population maximum."""
    return _scaled_ratio(
        numerator=row.vol_long_waits,
        denominator=(
            normalisation.max_long_wait_volume
        ),
    )


def _scaled_ratio(
    *,
    numerator: int,
    denominator: int,
) -> int:
    """Return a deterministic ratio scaled to an integer.

    Zero denominators are permitted only when the numerator
    is also zero.

    Invalid population references are rejected rather than
    producing coefficients outside the intended scale.
    """
    if numerator < 0:
        raise ValueError(
            "Objective ratio numerator must not be negative."
        )

    if denominator < 0:
        raise ValueError(
            "Objective ratio denominator must not be negative."
        )

    if numerator > denominator:
        raise ValueError(
            "Objective ratio numerator must not exceed "
            "the denominator."
        )

    if denominator == 0:
        return 0

    return (
        numerator
        * OBJECTIVE_SCORE_SCALE
        // denominator
    )


def add_waitlist_recovery_objective(
    model: cp_model.CpModel,
    *,
    inputs: Sequence[OptimisationInputRow],
    allocation_variables: Mapping[
        AllocationKey,
        cp_model.IntVar,
    ],
    scenario: OptimisationScenario,
) -> dict[AllocationKey, int]:
    """Add the configured capacity-allocation objective.

    The existing function name is retained for backwards
    compatibility with the solver orchestration layer.

    The selected strategy determines the coefficients.
    """
    coefficients = build_objective_coefficients(
        inputs,
        scenario=scenario,
    )

    _validate_objective_variables(
        coefficients=coefficients,
        allocation_variables=allocation_variables,
    )

    objective_terms = [
        allocation_variables[key] * coefficient
        for key, coefficient in coefficients.items()
    ]

    if objective_terms:
        model.maximize(
            sum(objective_terms)
        )
    else:
        model.maximize(0)

    return coefficients


def _validate_objective_variables(
    *,
    coefficients: ObjectiveCoefficients,
    allocation_variables: Mapping[
        AllocationKey,
        cp_model.IntVar,
    ],
) -> None:
    """Ensure objective terms and allocation variables share one grain."""
    expected_keys = set(coefficients)
    actual_keys = set(allocation_variables)

    missing_keys = expected_keys - actual_keys
    unexpected_keys = actual_keys - expected_keys

    if not missing_keys and not unexpected_keys:
        return

    messages: list[str] = []

    if missing_keys:
        messages.append(
            "missing allocation variables for: "
            + _format_keys(missing_keys)
        )

    if unexpected_keys:
        messages.append(
            "unexpected allocation variables for: "
            + _format_keys(unexpected_keys)
        )

    raise ValueError(
        "Objective-variable contract mismatch: "
        + "; ".join(messages)
        + "."
    )


def _format_keys(
    keys: set[AllocationKey],
) -> str:
    """Return deterministic text for optimisation keys."""
    return ", ".join(
        f"{facility_key} / {service_key}"
        for facility_key, service_key in sorted(keys)
    )