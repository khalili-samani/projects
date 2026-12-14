
"""Typed loading and validation for optimisation scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Literal, cast

import yaml

ResourceKind = Literal[
    "specialty",
    "category",
]

ObjectiveStrategy = Literal[
    "baseline_recovery",
    "absolute_waiting",
    "absolute_long_waits",
    "hybrid",
]

SUPPORTED_OBJECTIVE_STRATEGIES = frozenset(
    {
        "baseline_recovery",
        "absolute_waiting",
        "absolute_long_waits",
        "hybrid",
    }
)


@dataclass(frozen=True, slots=True)
class ScenarioMetadata:
    """Human-readable metadata describing an optimisation scenario."""

    name: str
    description: str
    resource_kind: ResourceKind
    synthetic_assumptions: bool
    notes: str


@dataclass(frozen=True, slots=True)
class CapacityConfig:
    """Capacity assumptions supplied to the optimisation model."""

    total_additional_cases: int
    default_max_additional_cases_per_service: int


@dataclass(frozen=True, slots=True)
class ObjectiveConfig:
    """Strategy and weights used by the optimisation model.

    Existing configurations remain backwards compatible because
    baseline_recovery is the default objective strategy.

    Weight semantics depend on the selected strategy:

    baseline_recovery:
        waiting_weight controls the constant recovery component.
        long_wait_weight controls relative long-wait burden.

    absolute_waiting:
        waiting_weight controls normalised waiting volume.

    absolute_long_waits:
        long_wait_weight controls normalised long-wait volume.

    hybrid:
        waiting_weight controls normalised waiting volume.
        long_wait_weight controls normalised long-wait volume.
        relative_long_wait_weight controls relative long-wait burden.
    """

    waiting_weight: int
    long_wait_weight: int
    strategy: ObjectiveStrategy = "baseline_recovery"
    relative_long_wait_weight: int = 0

    def __post_init__(self) -> None:
        """Validate strategy-specific objective invariants."""
        if self.strategy not in SUPPORTED_OBJECTIVE_STRATEGIES:
            raise ValueError(
                "Unsupported objective strategy: "
                f"{self.strategy!r}."
            )

        weights = {
            "waiting_weight": self.waiting_weight,
            "long_wait_weight": self.long_wait_weight,
            "relative_long_wait_weight": (
                self.relative_long_wait_weight
            ),
        }

        for name, value in weights.items():
            if isinstance(value, bool) or not isinstance(
                value,
                int,
            ):
                raise ValueError(
                    f"Objective field {name!r} must be an integer."
                )

            if value < 0:
                raise ValueError(
                    f"Objective field {name!r} must not be negative."
                )

        if not any(weights.values()):
            raise ValueError(
                "At least one objective weight must be greater than zero."
            )

        if self.strategy == "baseline_recovery":
            if self.relative_long_wait_weight != 0:
                raise ValueError(
                    "relative_long_wait_weight must be zero for "
                    "the baseline_recovery strategy."
                )

        elif self.strategy == "absolute_waiting":
            if self.waiting_weight == 0:
                raise ValueError(
                    "waiting_weight must be greater than zero for "
                    "the absolute_waiting strategy."
                )

            if (
                self.long_wait_weight != 0
                or self.relative_long_wait_weight != 0
            ):
                raise ValueError(
                    "Only waiting_weight may be positive for "
                    "the absolute_waiting strategy."
                )

        elif self.strategy == "absolute_long_waits":
            if self.long_wait_weight == 0:
                raise ValueError(
                    "long_wait_weight must be greater than zero for "
                    "the absolute_long_waits strategy."
                )

            if (
                self.waiting_weight != 0
                or self.relative_long_wait_weight != 0
            ):
                raise ValueError(
                    "Only long_wait_weight may be positive for "
                    "the absolute_long_waits strategy."
                )


@dataclass(frozen=True, slots=True)
class ConstraintConfig:
    """Constraint switches controlling model behaviour."""

    enforce_waiting_volume_ceiling: bool
    enforce_service_capacity_ceiling: bool


@dataclass(frozen=True, slots=True)
class SolverConfig:
    """OR-Tools solver settings."""

    max_time_seconds: float
    num_search_workers: int
    random_seed: int


@dataclass(frozen=True, slots=True)
class OptimisationScenario:
    """Complete validated optimisation scenario."""

    scenario: ScenarioMetadata
    capacity: CapacityConfig
    objective: ObjectiveConfig
    constraints: ConstraintConfig
    solver: SolverConfig


def load_scenario(
    path: Path,
) -> OptimisationScenario:
    """Load and validate an optimisation scenario YAML file.

    Raises
    ------
    FileNotFoundError
        If the scenario file does not exist.
    ValueError
        If the YAML structure or any scenario value is invalid.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Scenario file does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Scenario path is not a file: {path}"
        )

    try:
        raw = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Scenario YAML could not be parsed: {path}"
        ) from exc

    if not isinstance(raw, dict):
        raise ValueError(
            "Scenario YAML must contain a mapping at the root."
        )

    data = cast(dict[str, Any], raw)

    return parse_scenario(data)


def parse_scenario(
    data: dict[str, Any],
) -> OptimisationScenario:
    """Validate a parsed scenario mapping."""
    scenario_section = _required_mapping(
        data,
        "scenario",
    )

    capacity_section = _required_mapping(
        data,
        "capacity",
    )

    objective_section = _required_mapping(
        data,
        "objective",
    )

    constraints_section = _required_mapping(
        data,
        "constraints",
    )

    solver_section = _required_mapping(
        data,
        "solver",
    )

    scenario = ScenarioMetadata(
        name=_required_text(
            scenario_section,
            "name",
        ),
        description=_required_text(
            scenario_section,
            "description",
        ),
        resource_kind=_required_resource_kind(
            scenario_section,
            "resource_kind",
        ),
        synthetic_assumptions=_required_bool(
            scenario_section,
            "synthetic_assumptions",
        ),
        notes=_required_text(
            scenario_section,
            "notes",
        ),
    )

    if not scenario.synthetic_assumptions:
        raise ValueError(
            "Optimisation scenario configurations must explicitly "
            "declare synthetic_assumptions: true unless a future "
            "scenario is backed by independently verified capacity data."
        )

    capacity = CapacityConfig(
        total_additional_cases=_required_non_negative_int(
            capacity_section,
            "total_additional_cases",
        ),
        default_max_additional_cases_per_service=(
            _required_non_negative_int(
                capacity_section,
                "default_max_additional_cases_per_service",
            )
        ),
    )

    objective = _parse_objective_config(
        objective_section
    )

    constraints = ConstraintConfig(
        enforce_waiting_volume_ceiling=_required_bool(
            constraints_section,
            "enforce_waiting_volume_ceiling",
        ),
        enforce_service_capacity_ceiling=_required_bool(
            constraints_section,
            "enforce_service_capacity_ceiling",
        ),
    )

    solver = SolverConfig(
        max_time_seconds=_required_positive_float(
            solver_section,
            "max_time_seconds",
        ),
        num_search_workers=_required_positive_int(
            solver_section,
            "num_search_workers",
        ),
        random_seed=_required_non_negative_int(
            solver_section,
            "random_seed",
        ),
    )

    return OptimisationScenario(
        scenario=scenario,
        capacity=capacity,
        objective=objective,
        constraints=constraints,
        solver=solver,
    )


def _parse_objective_config(
    data: dict[str, Any],
) -> ObjectiveConfig:
    """Parse objective strategy and strategy-specific weights."""
    supported_fields = {
        "strategy",
        "waiting_weight",
        "long_wait_weight",
        "relative_long_wait_weight",
    }

    unexpected_fields = (
        set(data) - supported_fields
    )

    if unexpected_fields:
        formatted = ", ".join(
            sorted(unexpected_fields)
        )

        raise ValueError(
            "Unsupported objective configuration field(s): "
            f"{formatted}."
        )

    strategy = _optional_objective_strategy(
        data
    )

    waiting_weight = _required_non_negative_int(
        data,
        "waiting_weight",
    )

    long_wait_weight = _required_non_negative_int(
        data,
        "long_wait_weight",
    )

    relative_long_wait_weight = (
        _optional_non_negative_int(
            data,
            "relative_long_wait_weight",
            default=0,
        )
    )

    return ObjectiveConfig(
        waiting_weight=waiting_weight,
        long_wait_weight=long_wait_weight,
        strategy=strategy,
        relative_long_wait_weight=(
            relative_long_wait_weight
        ),
    )


def _optional_objective_strategy(
    data: dict[str, Any],
) -> ObjectiveStrategy:
    """Return the requested strategy or the legacy baseline default."""
    if "strategy" not in data:
        return "baseline_recovery"

    value = _required_text(
        data,
        "strategy",
    ).casefold()

    if value not in SUPPORTED_OBJECTIVE_STRATEGIES:
        supported = ", ".join(
            sorted(SUPPORTED_OBJECTIVE_STRATEGIES)
        )

        raise ValueError(
            "Unsupported objective strategy "
            f"{value!r}. Supported strategies: {supported}."
        )

    return cast(
        ObjectiveStrategy,
        value,
    )


def _required_mapping(
    data: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    """Return a required mapping section."""
    if key not in data:
        raise ValueError(
            f"Scenario configuration is missing section {key!r}."
        )

    value = data[key]

    if not isinstance(value, dict):
        raise ValueError(
            f"Scenario section {key!r} must be a mapping."
        )

    return {
        str(nested_key): nested_value
        for nested_key, nested_value in value.items()
    }


def _required_text(
    data: dict[str, Any],
    key: str,
) -> str:
    """Return a required non-empty string."""
    if key not in data:
        raise ValueError(
            f"Missing required scenario field {key!r}."
        )

    value = data[key]

    if not isinstance(value, str):
        raise ValueError(
            f"Scenario field {key!r} must be a string."
        )

    text = value.strip()

    if not text:
        raise ValueError(
            f"Scenario field {key!r} must not be empty."
        )

    return text


def _required_resource_kind(
    data: dict[str, Any],
    key: str,
) -> ResourceKind:
    """Return a supported optimisation resource kind."""
    value = _required_text(
        data,
        key,
    ).casefold()

    if value == "specialty":
        return "specialty"

    if value == "category":
        return "category"

    raise ValueError(
        "Scenario resource_kind must be either "
        "'specialty' or 'category'."
    )


def _required_bool(
    data: dict[str, Any],
    key: str,
) -> bool:
    """Return a required boolean."""
    if key not in data:
        raise ValueError(
            f"Missing required scenario field {key!r}."
        )

    value = data[key]

    if not isinstance(value, bool):
        raise ValueError(
            f"Scenario field {key!r} must be a boolean."
        )

    return value


def _required_non_negative_int(
    data: dict[str, Any],
    key: str,
) -> int:
    """Return a required integer greater than or equal to zero."""
    if key not in data:
        raise ValueError(
            f"Missing required scenario field {key!r}."
        )

    value = data[key]

    if isinstance(value, bool) or not isinstance(
        value,
        int,
    ):
        raise ValueError(
            f"Scenario field {key!r} must be an integer."
        )

    if value < 0:
        raise ValueError(
            f"Scenario field {key!r} must not be negative."
        )

    return cast(int, value)


def _optional_non_negative_int(
    data: dict[str, Any],
    key: str,
    *,
    default: int,
) -> int:
    """Return an optional non-negative integer."""
    if key not in data:
        return default

    return _required_non_negative_int(
        data,
        key,
    )


def _required_positive_int(
    data: dict[str, Any],
    key: str,
) -> int:
    """Return a required strictly positive integer."""
    value = _required_non_negative_int(
        data,
        key,
    )

    if value == 0:
        raise ValueError(
            f"Scenario field {key!r} must be greater than zero."
        )

    return value


def _required_positive_float(
    data: dict[str, Any],
    key: str,
) -> float:
    """Return a required finite, strictly positive numeric value."""
    if key not in data:
        raise ValueError(
            f"Missing required scenario field {key!r}."
        )

    value = data[key]

    if isinstance(value, bool):
        raise ValueError(
            f"Scenario field {key!r} must be numeric."
        )

    if not isinstance(value, int | float):
        raise ValueError(
            f"Scenario field {key!r} must be numeric."
        )

    numeric = float(value)

    if not isfinite(numeric):
        raise ValueError(
            f"Scenario field {key!r} must be finite."
        )

    if numeric <= 0:
        raise ValueError(
            f"Scenario field {key!r} must be greater than zero."
        )

    return numeric