"""Diagnostics and allocation metrics for optimisation results.

Provide descriptive metrics for synthetic capacity allocations,
including capacity utilisation, facility and service coverage,
allocation concentration and demand exposure.

These metrics describe optimisation decisions and observed demand.
They do not establish post-intervention healthcare outcomes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from qld_surgery_optimiser.optimisation.constraints import (
    AllocationKey,
    allocation_key,
)
from qld_surgery_optimiser.optimisation.models import (
    AllocationDecision,
    OptimisationInputRow,
    OptimisationSummary,
    ResourceKind,
)
from qld_surgery_optimiser.optimisation.scenarios import (
    OptimisationScenario,
)


@dataclass(frozen=True, slots=True)
class ServiceAllocationDiagnostic:
    """Diagnostic metrics for one facility-service allocation."""

    facility_key: str
    facility_name: str
    service_key: str
    service_name: str
    resource_kind: ResourceKind

    vol_waiting: int
    vol_long_waits: int
    long_wait_share: float

    additional_cases: int
    allocation_share_of_waiting: float

    receives_capacity: bool
    waiting_ceiling_binding: bool
    service_ceiling_binding: bool


@dataclass(frozen=True, slots=True)
class OptimisationDiagnostics:
    """Aggregate diagnostics for one solved optimisation scenario.

    Allocation shares and coverage ratios use a scale of zero to one.

    Concentration is measured using the Herfindahl-Hirschman Index
    (HHI), expressed on a scale of zero to 10,000.

    A zero HHI represents an allocation with no additional cases.
    """

    scenario_name: str
    status: str

    # Capacity utilisation
    total_capacity_available: int
    total_additional_cases: int
    unused_capacity: int
    capacity_utilisation: float

    # Service-level participation
    services_considered: int
    services_receiving_capacity: int
    services_without_capacity: int

    # Facility-level participation
    facilities_considered: int
    facilities_receiving_capacity: int

    # Allocation coverage
    facility_coverage_ratio: float
    service_coverage_ratio: float

    # Allocation concentration
    largest_facility_allocation_share: float
    top_three_facility_allocation_share: float
    largest_service_allocation_share: float
    facility_allocation_hhi: float
    service_allocation_hhi: float

    # Observed demand
    total_waiting_volume: int
    total_long_wait_volume: int

    # Demand represented by recipient services
    allocated_service_waiting_volume: int
    allocated_service_long_wait_volume: int
    waiting_volume_coverage_ratio: float
    long_wait_volume_coverage_ratio: float

    # Constraint diagnostics
    waiting_ceiling_binding_count: int
    service_ceiling_binding_count: int

    # Detailed facility-service diagnostics
    service_diagnostics: tuple[ServiceAllocationDiagnostic, ...]


def build_optimisation_diagnostics(
    *,
    inputs: Sequence[OptimisationInputRow],
    summary: OptimisationSummary,
    scenario: OptimisationScenario,
) -> OptimisationDiagnostics:
    """Build descriptive diagnostics for a solved optimisation result.

    Parameters
    ----------
    inputs
        Eligible facility-service observations supplied to the solver.
    summary
        Reconciled optimisation solution and allocation decisions.
    scenario
        Scenario configuration associated with the solution.

    Returns
    -------
    OptimisationDiagnostics
        Aggregate metrics and individual allocation diagnostics.

    Raises
    ------
    ValueError
        If the solution is invalid, inconsistent with the scenario,
        or does not reconcile with the optimisation inputs.
    """
    if summary.status not in {"optimal", "feasible"}:
        raise ValueError(
            "Allocation diagnostics require an optimal or feasible "
            "solver result."
        )

    if summary.scenario_name != scenario.scenario.name:
        raise ValueError(
            "Optimisation summary scenario_name does not match "
            "the supplied scenario."
        )

    _validate_input_context(
        inputs=inputs,
        scenario=scenario,
    )

    input_by_key = {
        allocation_key(row): row
        for row in inputs
    }

    allocation_by_key = _build_allocation_mapping(
        summary.allocations
    )

    input_keys = set(input_by_key)
    allocation_keys = set(allocation_by_key)

    if input_keys != allocation_keys:
        missing = sorted(input_keys - allocation_keys)
        unexpected = sorted(allocation_keys - input_keys)

        raise ValueError(
            "Allocation diagnostics require exactly one allocation "
            "for every optimisation input row. "
            f"Missing allocations: {_format_keys(missing)}. "
            f"Unexpected allocations: {_format_keys(unexpected)}."
        )

    # Build deterministic facility-service diagnostics.
    service_diagnostics = tuple(
        _build_service_diagnostic(
            row=input_by_key[key],
            allocation=allocation_by_key[key],
            scenario=scenario,
        )
        for key in sorted(input_keys)
    )

    services_receiving_capacity = sum(
        diagnostic.receives_capacity
        for diagnostic in service_diagnostics
    )

    waiting_ceiling_binding_count = sum(
        diagnostic.waiting_ceiling_binding
        for diagnostic in service_diagnostics
    )

    service_ceiling_binding_count = sum(
        diagnostic.service_ceiling_binding
        for diagnostic in service_diagnostics
    )

    capacity_utilisation = _safe_ratio(
        numerator=summary.total_additional_cases,
        denominator=summary.total_capacity_available,
    )

    # Group allocations using stable facility identifiers.
    # Facilities receiving zero cases remain in the population.
    facility_cases: dict[str, int] = {}

    for item in service_diagnostics:
        key = item.facility_key
        facility_cases[key] = (
            facility_cases.get(key, 0)
            + item.additional_cases
        )

    facilities = sorted(
        facility_cases.values(),
        reverse=True,
    )

    services = [
        item.additional_cases
        for item in service_diagnostics
    ]

    recipients = sum(
        cases > 0
        for cases in facilities
    )

    allocated = summary.total_additional_cases

    # Calculate observed demand across the eligible population.
    waiting = sum(
        item.vol_waiting
        for item in service_diagnostics
    )

    long_waits = sum(
        item.vol_long_waits
        for item in service_diagnostics
    )

    # Measure demand represented by services receiving capacity.
    # These volumes must not be interpreted as completed treatments.
    selected = [
        item
        for item in service_diagnostics
        if item.receives_capacity
    ]

    selected_waiting = sum(
        item.vol_waiting
        for item in selected
    )

    selected_long = sum(
        item.vol_long_waits
        for item in selected
    )

    return OptimisationDiagnostics(
        scenario_name=summary.scenario_name,
        status=summary.status,
        total_capacity_available=summary.total_capacity_available,
        total_additional_cases=allocated,
        unused_capacity=summary.unused_capacity,
        capacity_utilisation=capacity_utilisation,
        services_considered=len(services),
        services_receiving_capacity=services_receiving_capacity,
        services_without_capacity=(
            len(services)
            - services_receiving_capacity
        ),
        facilities_considered=len(facilities),
        facilities_receiving_capacity=recipients,
        facility_coverage_ratio=_safe_ratio(
            numerator=recipients,
            denominator=len(facilities),
        ),
        service_coverage_ratio=_safe_ratio(
            numerator=services_receiving_capacity,
            denominator=len(services),
        ),
        largest_facility_allocation_share=_safe_ratio(
            numerator=max(facilities, default=0),
            denominator=allocated,
        ),
        top_three_facility_allocation_share=_safe_ratio(
            numerator=sum(facilities[:3]),
            denominator=allocated,
        ),
        largest_service_allocation_share=_safe_ratio(
            numerator=max(services, default=0),
            denominator=allocated,
        ),
        facility_allocation_hhi=_allocation_hhi(facilities),
        service_allocation_hhi=_allocation_hhi(services),
        total_waiting_volume=waiting,
        total_long_wait_volume=long_waits,
        allocated_service_waiting_volume=selected_waiting,
        allocated_service_long_wait_volume=selected_long,
        waiting_volume_coverage_ratio=_safe_ratio(
            numerator=selected_waiting,
            denominator=waiting,
        ),
        long_wait_volume_coverage_ratio=_safe_ratio(
            numerator=selected_long,
            denominator=long_waits,
        ),
        waiting_ceiling_binding_count=waiting_ceiling_binding_count,
        service_ceiling_binding_count=service_ceiling_binding_count,
        service_diagnostics=service_diagnostics,
    )


def _build_service_diagnostic(
    *,
    row: OptimisationInputRow,
    allocation: AllocationDecision,
    scenario: OptimisationScenario,
) -> ServiceAllocationDiagnostic:
    """Build diagnostics for one facility-service allocation."""
    if (
        allocation.additional_cases > row.vol_waiting
        and scenario.constraints.enforce_waiting_volume_ceiling
    ):
        raise ValueError(
            "Allocation exceeds waiting volume while the "
            "waiting-volume ceiling is enabled."
        )

    long_wait_share = _safe_ratio(
        numerator=row.vol_long_waits,
        denominator=row.vol_waiting,
    )

    allocation_share_of_waiting = _safe_ratio(
        numerator=allocation.additional_cases,
        denominator=row.vol_waiting,
    )

    waiting_ceiling_binding = (
        scenario.constraints.enforce_waiting_volume_ceiling
        and allocation.additional_cases == row.vol_waiting
    )

    service_ceiling_binding = (
        scenario.constraints.enforce_service_capacity_ceiling
        and allocation.additional_cases
        == scenario.capacity.default_max_additional_cases_per_service
    )

    return ServiceAllocationDiagnostic(
        facility_key=row.facility_key,
        facility_name=row.facility_name,
        service_key=row.service_key,
        service_name=row.service_name,
        resource_kind=row.resource_kind,
        vol_waiting=row.vol_waiting,
        vol_long_waits=row.vol_long_waits,
        long_wait_share=long_wait_share,
        additional_cases=allocation.additional_cases,
        allocation_share_of_waiting=allocation_share_of_waiting,
        receives_capacity=allocation.additional_cases > 0,
        waiting_ceiling_binding=waiting_ceiling_binding,
        service_ceiling_binding=service_ceiling_binding,
    )


def _build_allocation_mapping(
    allocations: Sequence[AllocationDecision],
) -> dict[AllocationKey, AllocationDecision]:
    """Return allocations keyed by facility and service.

    Reject duplicate decisions to prevent double-counting when
    calculating aggregate diagnostic metrics.
    """
    result: dict[AllocationKey, AllocationDecision] = {}

    for allocation in allocations:
        key = (
            allocation.facility_key,
            allocation.service_key,
        )

        if key in result:
            raise ValueError(
                "Optimisation summary contains duplicate "
                "facility-service allocations: "
                f"{key[0]} / {key[1]}."
            )

        result[key] = allocation

    return result


def _validate_input_context(
    *,
    inputs: Sequence[OptimisationInputRow],
    scenario: OptimisationScenario,
) -> None:
    """Validate the analytical context required for diagnostics."""
    input_keys = [
        allocation_key(row)
        for row in inputs
    ]

    if len(input_keys) != len(set(input_keys)):
        raise ValueError(
            "Optimisation diagnostic inputs contain duplicate "
            "facility-service keys."
        )

    resource_kinds = {
        row.resource_kind
        for row in inputs
    }

    if len(resource_kinds) > 1:
        raise ValueError(
            "Optimisation diagnostic inputs must contain exactly "
            "one resource_kind."
        )

    if (
        resource_kinds
        and scenario.scenario.resource_kind not in resource_kinds
    ):
        raise ValueError(
            "Scenario resource_kind does not match diagnostic "
            "input rows."
        )

    reporting_periods = {
        row.reporting_period
        for row in inputs
    }

    if len(reporting_periods) > 1:
        raise ValueError(
            "Optimisation diagnostic inputs must contain exactly "
            "one reporting period."
        )


def _safe_ratio(
    *,
    numerator: int,
    denominator: int,
) -> float:
    """Return a ratio while treating a zero denominator as zero."""
    if denominator == 0:
        return 0.0

    return numerator / denominator


def _allocation_hhi(
    counts: Sequence[int],
) -> float:
    """Calculate the Herfindahl-Hirschman Index for allocations.

    The index is calculated as the sum of squared allocation
    proportions multiplied by 10,000.

    A single recipient receiving all allocated cases produces
    an HHI of 10,000. Four equally sized allocations produce
    an HHI of 2,500.

    Return zero when no additional cases are allocated.
    """
    total = sum(counts)

    if not total:
        return 0.0

    return (
        10_000
        * sum(count * count for count in counts)
        / (total * total)
    )


def _format_keys(
    keys: Sequence[AllocationKey],
) -> str:
    """Format facility-service keys for validation messages."""
    if not keys:
        return "none"

    return ", ".join(
        f"{facility_key} / {service_key}"
        for facility_key, service_key in keys
    )