"""Command-line interface for project administration and pipeline execution."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from qld_surgery_optimiser import __version__
from qld_surgery_optimiser.config import (
    create_required_directories,
    get_settings,
    load_base_config,
    load_scenario_config,
)
from qld_surgery_optimiser.exceptions import (
    ConfigurationError,
    DataValidationError,
    DownloadError,
    EntityResolutionError,
    SourceDiscoveryError,
)
from qld_surgery_optimiser.ingestion.ckan_client import CkanClient
from qld_surgery_optimiser.ingestion.pipeline import run_ingestion
from qld_surgery_optimiser.logging_config import configure_logging
from qld_surgery_optimiser.optimisation.comparison import run_scenario_comparison
from qld_surgery_optimiser.optimisation.pipeline import (
    run_optimisation_pipeline,
)
from qld_surgery_optimiser.optimisation.sensitivity import (
    parse_integer_list,
    run_sensitivity_analysis,
)
from qld_surgery_optimiser.processing.warehouse import build_warehouse
from qld_surgery_optimiser.validation.pipeline import run_validation

app = typer.Typer(
    name="qld-surgery",
    help="Queensland elective surgery capacity optimisation tools.",
    no_args_is_help=True,
)

logger = logging.getLogger(__name__)


def _serialise_path(
    value: object,
) -> object:
    """Convert paths to strings for JSON output."""
    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        "Object is not JSON serialisable: "
        f"{type(value).__name__}"
    )


def _parse_reporting_period(
    value: str | None,
) -> date | None:
    """Parse an optional ISO reporting period for optimisation."""
    if value is None:
        return None

    try:
        return date.fromisoformat(
            value
        )
    except ValueError as exc:
        raise ValueError(
            "Reporting period must use ISO date format YYYY-MM-DD."
        ) from exc


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Display the installed package version.",
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Run project administration and pipeline commands."""
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command("doctor")
def doctor() -> None:
    """Validate configuration and create required directories."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        base_config = load_base_config(
            settings.base_config_path
        )

        scenario = load_scenario_config(
            settings.default_scenario_path
        )

        created = create_required_directories(
            settings
        )

    except ConfigurationError as exc:
        logger.error(
            "Configuration health check failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Configuration error: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    typer.echo(
        "Configuration health check passed."
    )

    typer.echo(
        f"Project: {base_config.project.name}"
    )

    typer.echo(
        f"Default scenario: "
        f"{scenario.scenario.name}"
    )

    if created:
        typer.echo(
            "Created directories:"
        )

        for path in created:
            typer.echo(
                f"  - {path}"
            )
    else:
        typer.echo(
            "All required directories already exist."
        )


@app.command("show-config")
def show_config(
    scenario_path: Annotated[
        Path | None,
        typer.Option(
            "--scenario",
            help="Optional scenario YAML file to display.",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
) -> None:
    """Display resolved non-secret configuration."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    selected_scenario = (
        scenario_path
        or settings.default_scenario_path
    )

    try:
        base_config = load_base_config(
            settings.base_config_path
        )

        scenario = load_scenario_config(
            selected_scenario
        )

    except ConfigurationError as exc:
        typer.echo(
            f"Configuration error: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    payload = {
        "settings": settings.model_dump(
            mode="python"
        ),
        "base_config": (
            base_config.model_dump(
                mode="python"
            )
        ),
        "scenario": scenario.model_dump(
            mode="python"
        ),
    }

    typer.echo(
        json.dumps(
            payload,
            indent=2,
            default=_serialise_path,
            ensure_ascii=False,
        )
    )


@app.command("discover")
def discover() -> None:
    """Discover eligible upstream elective-surgery resources."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        base_config = load_base_config(
            settings.base_config_path
        )

        source_config = (
            base_config.sources.queensland_open_data
        )

        with CkanClient(
            source_config,
            timeout_seconds=(
                settings.request_timeout_seconds
            ),
            max_retries=(
                settings.request_max_retries
            ),
            retry_backoff_seconds=(
                settings.request_retry_backoff_seconds
            ),
            user_agent=settings.user_agent,
        ) as client:
            dataset, resources = (
                client.get_dataset()
            )

    except (
        ConfigurationError,
        SourceDiscoveryError,
    ) as exc:
        logger.exception(
            "Source discovery failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Discovery failed: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Dataset: {dataset.title}"
    )

    typer.echo(
        f"Eligible resources: "
        f"{len(resources)}"
    )

    for resource in resources:
        typer.echo(
            f"[{resource.resource_kind}] "
            f"{resource.name} "
            f"({resource.resource_id})"
        )


@app.command("ingest")
def ingest(
    latest_only: Annotated[
        bool,
        typer.Option(
            "--latest-only",
            help=(
                "Retrieve only the most recent "
                "Category and Speciality resources."
            ),
        ),
    ] = False,
) -> None:
    """Download raw resources and update source lineage."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        create_required_directories(
            settings
        )

        base_config = load_base_config(
            settings.base_config_path
        )

        summary = run_ingestion(
            settings=settings,
            base_config=base_config,
            latest_only=latest_only,
        )

    except (
        ConfigurationError,
        SourceDiscoveryError,
        DownloadError,
    ) as exc:
        logger.exception(
            "Ingestion failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Ingestion failed: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    typer.echo(
        "Ingestion completed successfully."
    )

    typer.echo(
        f"Resources discovered: "
        f"{summary.resources_discovered}"
    )

    typer.echo(
        f"Resources selected: "
        f"{summary.resources_selected}"
    )

    typer.echo(
        f"New raw files: "
        f"{summary.resources_downloaded}"
    )

    typer.echo(
        f"Already present: "
        f"{summary.resources_already_present}"
    )

    typer.echo(
        f"Manifest: "
        f"{summary.manifest_path}"
    )


@app.command("validate")
def validate() -> None:
    """Validate raw resources and quarantine invalid observations."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        create_required_directories(
            settings
        )

        base_config = load_base_config(
            settings.base_config_path
        )

        summary = run_validation(
            settings=settings,
            base_config=base_config,
        )

    except (
        ConfigurationError,
        DataValidationError,
    ) as exc:
        logger.exception(
            "Validation failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Validation failed: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    typer.echo(
        "Validation completed."
    )

    typer.echo(
        f"Files processed: "
        f"{summary.files_processed}"
    )

    typer.echo(
        f"Files passed: "
        f"{summary.files_passed}"
    )

    typer.echo(
        f"Files failed: "
        f"{summary.files_failed}"
    )

    typer.echo(
        f"Rows read: "
        f"{summary.rows_read}"
    )

    typer.echo(
        f"Rows valid: "
        f"{summary.rows_valid}"
    )

    typer.echo(
        f"Rows quarantined: "
        f"{summary.rows_quarantined}"
    )

    typer.echo(
        f"Quality report: "
        f"{summary.report_path}"
    )


@app.command("warehouse")
def warehouse() -> None:
    """Build canonical Parquet datasets and DuckDB warehouse."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        create_required_directories(
            settings
        )

        summary = build_warehouse(
            settings=settings
        )

    except (
        DataValidationError,
        EntityResolutionError,
    ) as exc:
        logger.exception(
            "Warehouse build failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Warehouse build failed: {exc}",
            err=True,
        )

        raise typer.Exit(code=1) from exc

    typer.echo(
        "Warehouse build completed."
    )

    typer.echo(
        f"Validated files: "
        f"{summary.validated_files}"
    )

    typer.echo(
        f"Canonical rows: "
        f"{summary.canonical_rows}"
    )

    typer.echo(
        f"Longitudinal rows: "
        f"{summary.longitudinal_rows}"
    )

    typer.echo(
        f"Canonical duplicates removed: "
        f"{summary.duplicate_canonical_keys_removed}"
    )

    typer.echo(
        f"Facilities: "
        f"{summary.facility_count}"
    )

    typer.echo(
        f"Specialties: "
        f"{summary.specialty_count}"
    )

    typer.echo(
        f"Urgency categories: "
        f"{summary.urgency_category_count}"
    )

    typer.echo(
        f"Reporting periods: "
        f"{summary.reporting_period_count}"
    )

    typer.echo(
        f"DuckDB: "
        f"{summary.duckdb_path}"
    )

    typer.echo(
        f"Reconciliation report: "
        f"{summary.reconciliation_report_path}"
    )


@app.command("optimise")
def optimise(
    analytical_data_path: Annotated[
        Path,
        typer.Option(
            "--analytical-data",
            help=(
                "Canonical or longitudinal analytical Parquet "
                "dataset used to build optimisation inputs."
            ),
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    scenario_path: Annotated[
        Path,
        typer.Option(
            "--scenario",
            help=(
                "Dedicated Phase 5 optimisation scenario YAML file."
            ),
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output_directory: Annotated[
        Path,
        typer.Option(
            "--output-dir",
            help=(
                "Directory where scenario-specific optimisation "
                "outputs will be written."
            ),
            file_okay=False,
            dir_okay=True,
        ),
    ] = Path(
        "reports/outputs/optimisation"
    ),
    reporting_period: Annotated[
        str | None,
        typer.Option(
            "--reporting-period",
            help=(
                "Optional reporting period in YYYY-MM-DD format. "
                "When omitted, the latest available period for the "
                "scenario resource family is used."
            ),
        ),
    ] = None,
) -> None:
    """Run the Phase 5 elective-surgery capacity optimisation pipeline."""
    settings = get_settings()

    configure_logging(
        settings.log_level,
        json_output=True,
    )

    try:
        selected_reporting_period = _parse_reporting_period(
            reporting_period
        )

        result = run_optimisation_pipeline(
            analytical_data_path=analytical_data_path,
            scenario_path=scenario_path,
            output_directory=output_directory,
            reporting_period=selected_reporting_period,
        )

    except (
        FileNotFoundError,
        ValueError,
    ) as exc:
        logger.exception(
            "Optimisation failed",
            extra={"error": str(exc)},
        )

        typer.echo(
            f"Optimisation failed: {exc}",
            err=True,
        )

        raise typer.Exit(
            code=1
        ) from exc

    typer.echo(
        "Optimisation completed successfully."
    )

    typer.echo(
        f"Scenario: "
        f"{result.summary.scenario_name}"
    )

    typer.echo(
        f"Solver status: "
        f"{result.summary.status}"
    )

    typer.echo(
        f"Capacity available: "
        f"{result.summary.total_capacity_available}"
    )

    typer.echo(
        f"Additional cases allocated: "
        f"{result.summary.total_additional_cases}"
    )

    typer.echo(
        f"Unused capacity: "
        f"{result.summary.unused_capacity}"
    )

    typer.echo(
        f"Capacity utilisation: "
        f"{result.diagnostics.capacity_utilisation:.1%}"
    )

    typer.echo(
        f"Allocations: "
        f"{result.allocations_path}"
    )

    typer.echo(
        f"Summary: "
        f"{result.summary_path}"
    )

    typer.echo(
        f"Diagnostics: "
        f"{result.diagnostics_path}"
    )


@app.command("compare")
def compare(
    results_directory: Annotated[
        Path,
        typer.Option("--results-dir", exists=True, file_okay=False),
    ],
    output_directory: Annotated[
        Path,
        typer.Option("--output-dir", file_okay=False),
    ] = Path("reports/outputs/comparison"),
    scenarios_directory: Annotated[
        Path | None,
        typer.Option(
            "--scenarios-dir",
            help="Explicit configuration directory for legacy runs.",
            exists=True,
            file_okay=False,
        ),
    ] = None,
) -> None:
    """Compare validated optimisation scenarios and export analytical reports."""
    try:
        result = run_scenario_comparison(
            results_directory=results_directory,
            output_directory=output_directory,
            scenarios_directory=scenarios_directory,
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"Comparison failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Comparison completed successfully. Scenarios: {result.scenario_count}")
    typer.echo(f"Scenario CSV: {result.summary_csv}")
    typer.echo(f"Scenario JSON: {result.summary_json}")
    typer.echo(f"Facility allocations: {result.facility_csv}")
    typer.echo(f"Service allocations: {result.service_csv}")
    typer.echo(f"Report: {result.report_markdown}")


@app.command("sensitivity")
def sensitivity(
    analytical_data_path: Annotated[
        Path,
        typer.Option("--analytical-data", exists=True, dir_okay=False),
    ],
    scenarios_directory: Annotated[
        Path,
        typer.Option("--scenarios-dir", exists=True, file_okay=False),
    ] = Path("configs/scenarios"),
    output_directory: Annotated[
        Path,
        typer.Option("--output-dir", file_okay=False),
    ] = Path("reports/outputs/sensitivity"),
    capacities: Annotated[
        str,
        typer.Option("--capacities", help="Comma-separated synthetic capacity budgets."),
    ] = "0,50,100,200,500",
    hybrid_long_wait_weights: Annotated[
        str,
        typer.Option(
            "--hybrid-long-wait-weights",
            help="Comma-separated hybrid absolute long-wait weights.",
        ),
    ] = "1,2,4,8",
    reporting_period: Annotated[
        str | None,
        typer.Option("--reporting-period", help="Optional ISO date (YYYY-MM-DD)."),
    ] = None,
) -> None:
    """Run controlled capacity and objective-weight sensitivity experiments."""
    try:
        result = run_sensitivity_analysis(
            analytical_data_path=analytical_data_path,
            scenarios_directory=scenarios_directory,
            output_directory=output_directory,
            capacities=parse_integer_list(capacities, label="Capacities"),
            hybrid_long_wait_weights=parse_integer_list(
                hybrid_long_wait_weights, label="Hybrid long-wait weights"
            ),
            reporting_period=_parse_reporting_period(reporting_period),
        )
    except (OSError, ValueError) as exc:
        typer.echo(f"Sensitivity analysis failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("Sensitivity analysis completed successfully.")
    typer.echo(f"Experiments: {result.experiment_count}")
    typer.echo(f"Optimal: {result.optimal_count}")
    typer.echo(f"Feasible: {result.feasible_count}")
    typer.echo(f"Experiments CSV: {result.summary_csv}")
    typer.echo(f"Allocations CSV: {result.allocations_csv}")
    typer.echo(f"Summary JSON: {result.summary_json}")
    typer.echo(f"Report: {result.report_markdown}")


if __name__ == "__main__":
    app()
