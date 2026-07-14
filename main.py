"""
main.py
-------
Production-safe entry point for the legal contract extraction pipeline.

The pipeline:

1. Loads a deterministic subset of raw CUAD PDF contracts.
2. Normalizes the extracted text.
3. Uses Gemini to extract:
   - Termination clauses
   - Confidentiality clauses
   - Liability clauses
4. Generates a factual 100-150 word summary.
5. Saves CSV and JSON outputs.
6. Creates checkpoints so interrupted runs can resume safely.
7. Validates row count, schema consistency, grounding, and summary length.

Usage:
    python main.py

Configuration is loaded from the local .env file.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from src.data_loader import load_cuad_subset
from src.evaluate import evaluate_contract, summarize_eval
from src.llm_extractor import extract_clauses_and_summary
from src.preprocessor import normalize_text


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(
    dotenv_path=ENV_PATH,
    override=True,
)


def _read_boolean_environment_variable(
    variable_name: str,
    default: bool,
) -> bool:
    """Read a boolean value such as true, false, 1, or 0 from .env."""

    raw_value = os.getenv(variable_name)

    if raw_value is None:
        return default

    return raw_value.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


NUM_CONTRACTS = int(
    os.getenv(
        "NUM_CONTRACTS",
        "50",
    )
)

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash",
)

FEW_SHOT = _read_boolean_environment_variable(
    "FEW_SHOT",
    True,
)

RUN_EVALUATION = _read_boolean_environment_variable(
    "RUN_EVALUATION",
    True,
)

PIPELINE_VERSION = "2.0"

OUTPUT_DIR = PROJECT_ROOT / "outputs"

RESULTS_CSV_PATH = OUTPUT_DIR / "results.csv"
RESULTS_JSON_PATH = OUTPUT_DIR / "results.json"
FAILURES_PATH = OUTPUT_DIR / "failures.json"
CHECKPOINT_PATH = OUTPUT_DIR / "pipeline_checkpoint.json"
EVALUATION_PATH = OUTPUT_DIR / "evaluation_report.json"
VALIDATION_PATH = OUTPUT_DIR / "validation_report.json"
LOG_PATH = OUTPUT_DIR / "pipeline.log"

REQUIRED_ASSIGNMENT_COLUMNS = (
    "contract_id",
    "summary",
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)

CLAUSE_FIELDS = (
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _configure_logging() -> None:
    """Configure both terminal and file logging."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s "
            "[%(levelname)s] "
            "%(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                LOG_PATH,
                encoding="utf-8",
            ),
        ],
        force=True,
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safe file writing
# ---------------------------------------------------------------------------

def _json_default(value: Any) -> Any:
    """
    Convert common non-standard numeric objects into JSON-safe values.
    """

    if hasattr(value, "item"):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


def _atomic_write_json(
    data: Any,
    destination: Path,
) -> None:
    """
    Write JSON to a temporary file and atomically replace the destination.

    This prevents a cancelled process from leaving a partially written file.
    """

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        )

    temporary_path.replace(
        destination
    )


def _atomic_write_csv(
    dataframe: pd.DataFrame,
    destination: Path,
) -> None:
    """Write a CSV file atomically."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = destination.with_suffix(
        destination.suffix + ".tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(
        destination
    )


# ---------------------------------------------------------------------------
# Result construction
# ---------------------------------------------------------------------------

def _word_count(text: str) -> int:
    """Count words using the same rule as the LLM validation layer."""

    return len(
        re.findall(
            r"\b[\w'-]+\b",
            text,
        )
    )


def _base_contract_metadata(
    contract: Any,
    source_char_count: int,
) -> dict[str, Any]:
    """Return metadata shared by successful and failed rows."""

    return {
        "contract_id": contract.contract_id,
        "model_name": MODEL_NAME,
        "few_shot": FEW_SHOT,
        "source_page_count": getattr(
            contract,
            "page_count",
            None,
        ),
        "source_char_count": source_char_count,
    }


def _build_success_row(
    contract: Any,
    extraction: dict[str, Any],
    clean_text: str,
) -> dict[str, Any]:
    """
    Flatten the nested LLM response into one CSV/JSON-compatible row.
    """

    summary = extraction["summary"].strip()

    summary_word_count = int(
        extraction.get(
            "summary_word_count",
            _word_count(summary),
        )
    )

    row: dict[str, Any] = {
        **_base_contract_metadata(
            contract,
            len(clean_text),
        ),
        "summary": summary,
        "termination_clause": (
            extraction["termination_clause"]["text"]
        ),
        "confidentiality_clause": (
            extraction["confidentiality_clause"]["text"]
        ),
        "liability_clause": (
            extraction["liability_clause"]["text"]
        ),
        "summary_word_count": summary_word_count,
        "processing_status": "success",
        "error_message": "",
    }

    for field in CLAUSE_FIELDS:
        clause = extraction[field]

        row[f"{field}_found"] = bool(
            clause["found"]
        )

        row[f"{field}_confidence"] = float(
            clause["confidence"]
        )

        row[f"{field}_grounded"] = clause[
            "grounded"
        ]

    return row


def _build_failure_row(
    contract: Any,
    error_message: str,
    processing_status: str,
) -> dict[str, Any]:
    """
    Create a structured failure row.

    A failed contract remains visible in the output instead of silently
    reducing the expected row count.
    """

    source_text = getattr(
        contract,
        "raw_text",
        "",
    ) or ""

    row: dict[str, Any] = {
        **_base_contract_metadata(
            contract,
            len(source_text),
        ),
        "summary": "",
        "termination_clause": "",
        "confidentiality_clause": "",
        "liability_clause": "",
        "summary_word_count": 0,
        "processing_status": processing_status,
        "error_message": error_message[:2000],
    }

    for field in CLAUSE_FIELDS:
        row[f"{field}_found"] = False
        row[f"{field}_confidence"] = 0.0
        row[f"{field}_grounded"] = None

    return row


# ---------------------------------------------------------------------------
# Checkpoint and resume support
# ---------------------------------------------------------------------------

def _run_configuration() -> dict[str, Any]:
    """Return the configuration that identifies this pipeline run."""

    return {
        "pipeline_version": PIPELINE_VERSION,
        "num_contracts": NUM_CONTRACTS,
        "model_name": MODEL_NAME,
        "few_shot": FEW_SHOT,
    }


def _load_checkpoint() -> dict[str, dict[str, Any]]:
    """
    Load successful and failed rows from a compatible checkpoint.

    Only successful rows are skipped during a resumed run. Failed rows are
    attempted again.
    """

    if not CHECKPOINT_PATH.exists():
        return {}

    try:
        checkpoint_data = json.loads(
            CHECKPOINT_PATH.read_text(
                encoding="utf-8"
            )
        )

    except Exception as error:
        logger.warning(
            "Checkpoint could not be read and will be ignored: %s",
            error,
        )
        return {}

    if checkpoint_data.get("run_configuration") != _run_configuration():
        logger.warning(
            "Existing checkpoint belongs to a different configuration "
            "and will not be reused."
        )
        return {}

    rows = checkpoint_data.get(
        "rows",
        [],
    )

    return {
        row["contract_id"]: row
        for row in rows
        if row.get("contract_id")
    }


def _save_checkpoint(
    rows_by_contract_id: dict[
        str,
        dict[str, Any],
    ],
    contracts: list[Any],
) -> None:
    """Persist current progress after every processed contract."""

    ordered_rows = [
        rows_by_contract_id[contract.contract_id]
        for contract in contracts
        if contract.contract_id in rows_by_contract_id
    ]

    checkpoint_data = {
        "run_configuration": _run_configuration(),
        "rows": ordered_rows,
    }

    _atomic_write_json(
        checkpoint_data,
        CHECKPOINT_PATH,
    )


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _evaluate_successful_row(
    row: dict[str, Any],
    contract: Any,
    evaluation_scores: list[dict[str, Any]],
) -> None:
    """
    Evaluate a successful extraction without allowing evaluation errors
    to invalidate the extraction itself.
    """

    if (
        not RUN_EVALUATION
        or not getattr(
            contract,
            "gold_labels",
            None,
        )
    ):
        return

    prediction = {
        field: row[field]
        for field in CLAUSE_FIELDS
    }

    try:
        score = evaluate_contract(
            prediction,
            contract.gold_labels,
        )

        if isinstance(score, dict):
            score = {
                "contract_id": contract.contract_id,
                **score,
            }

        else:
            score = {
                "contract_id": contract.contract_id,
                "score": score,
            }

        evaluation_scores.append(
            score
        )

    except Exception as error:
        logger.warning(
            "Evaluation failed for '%s', but extraction remains valid: %s",
            contract.contract_id,
            error,
        )


# ---------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------

def _validate_success_row(
    row: dict[str, Any],
) -> list[str]:
    """Validate one successful output row."""

    errors: list[str] = []

    contract_id = row.get(
        "contract_id",
        "<unknown>",
    )

    for column in REQUIRED_ASSIGNMENT_COLUMNS:
        if column not in row:
            errors.append(
                f"{contract_id}: missing required column '{column}'"
            )

    word_count = int(
        row.get(
            "summary_word_count",
            0,
        )
    )

    if not 100 <= word_count <= 150:
        errors.append(
            f"{contract_id}: summary contains "
            f"{word_count} words instead of 100-150"
        )

    for field in CLAUSE_FIELDS:
        text = str(
            row.get(
                field,
                "",
            )
        ).strip()

        found = bool(
            row.get(
                f"{field}_found",
                False,
            )
        )

        confidence = float(
            row.get(
                f"{field}_confidence",
                0.0,
            )
        )

        grounded = row.get(
            f"{field}_grounded"
        )

        if not 0.0 <= confidence <= 1.0:
            errors.append(
                f"{contract_id}: {field} confidence "
                "is outside the 0-1 range"
            )

        if found:
            if not text or text.lower() == "not found":
                errors.append(
                    f"{contract_id}: {field} has inconsistent "
                    "found/text values"
                )

            if grounded not in (
                True,
                False,
            ):
                errors.append(
                    f"{contract_id}: {field} has invalid "
                    "grounding status"
                )

        else:
            if text.lower() != "not found":
                errors.append(
                    f"{contract_id}: absent {field} must contain "
                    "'Not found'"
                )

            if grounded is not None:
                errors.append(
                    f"{contract_id}: absent {field} must have "
                    "grounded=None"
                )

    return errors


def _validate_final_results(
    rows: list[dict[str, Any]],
    expected_row_count: int,
) -> dict[str, Any]:
    """
    Validate the complete result set and create an auditable report.
    """

    errors: list[str] = []

    actual_row_count = len(rows)

    contract_ids = [
        row.get("contract_id")
        for row in rows
    ]

    duplicate_count = (
        len(contract_ids)
        - len(set(contract_ids))
    )

    successful_rows = [
        row
        for row in rows
        if row.get("processing_status") == "success"
    ]

    failed_rows = [
        row
        for row in rows
        if row.get("processing_status") != "success"
    ]

    if actual_row_count != expected_row_count:
        errors.append(
            f"Expected {expected_row_count} rows but found "
            f"{actual_row_count}."
        )

    if duplicate_count:
        errors.append(
            f"Found {duplicate_count} duplicate contract IDs."
        )

    for row in successful_rows:
        errors.extend(
            _validate_success_row(row)
        )

    if failed_rows:
        errors.append(
            f"{len(failed_rows)} contract(s) did not process successfully."
        )

    found_clause_count = 0
    grounded_clause_count = 0

    for row in successful_rows:
        for field in CLAUSE_FIELDS:
            if row.get(
                f"{field}_found"
            ):
                found_clause_count += 1

                if row.get(
                    f"{field}_grounded"
                ) is True:
                    grounded_clause_count += 1

    grounding_rate = (
        grounded_clause_count / found_clause_count
        if found_clause_count
        else None
    )

    validation_report = {
        "status": (
            "pass"
            if not errors
            else "fail"
        ),
        "expected_rows": expected_row_count,
        "actual_rows": actual_row_count,
        "successful_rows": len(successful_rows),
        "failed_rows": len(failed_rows),
        "duplicate_contract_ids": duplicate_count,
        "found_clause_count": found_clause_count,
        "grounded_clause_count": grounded_clause_count,
        "grounding_rate": grounding_rate,
        "errors": errors,
    }

    _atomic_write_json(
        validation_report,
        VALIDATION_PATH,
    )

    return validation_report


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    """Execute the complete contract-processing pipeline."""

    _configure_logging()

    if NUM_CONTRACTS <= 0:
        raise ValueError(
            "NUM_CONTRACTS must be greater than zero."
        )

    logger.info(
        "Pipeline version: %s",
        PIPELINE_VERSION,
    )

    logger.info(
        "Configuration: contracts=%s, model=%s, few_shot=%s",
        NUM_CONTRACTS,
        MODEL_NAME,
        FEW_SHOT,
    )

    logger.info(
        "Step 1/4: Loading %s contracts from raw CUAD PDFs.",
        NUM_CONTRACTS,
    )

    contracts = load_cuad_subset(
        num_contracts=NUM_CONTRACTS,
        # Preserve the verified 50-contract manifest during smaller tests.
        write_manifest_file=(
            NUM_CONTRACTS == 50
        ),
    )

    if len(contracts) != NUM_CONTRACTS:
        raise RuntimeError(
            f"Requested {NUM_CONTRACTS} contracts but loader returned "
            f"{len(contracts)}."
        )

    rows_by_contract_id = _load_checkpoint()

    evaluation_scores: list[
        dict[str, Any]
    ] = []

    logger.info(
        "Step 2/4: Running clause extraction and summarization."
    )

    for contract in tqdm(
        contracts,
        desc="Processing contracts",
    ):
        contract_id = contract.contract_id

        checkpoint_row = rows_by_contract_id.get(
            contract_id
        )

        if (
            checkpoint_row
            and checkpoint_row.get(
                "processing_status"
            ) == "success"
        ):
            logger.info(
                "Reusing successful checkpoint for '%s'.",
                contract_id,
            )

            _evaluate_successful_row(
                checkpoint_row,
                contract,
                evaluation_scores,
            )

            continue

        if contract.extraction_status != "ok":
            error_message = (
                "PDF extraction status: "
                f"{contract.extraction_status}"
            )

            logger.error(
                "PDF extraction failed for '%s': %s",
                contract_id,
                error_message,
            )

            row = _build_failure_row(
                contract=contract,
                error_message=error_message,
                processing_status="pdf_extraction_failed",
            )

            rows_by_contract_id[
                contract_id
            ] = row

            _save_checkpoint(
                rows_by_contract_id,
                contracts,
            )

            continue

        try:
            clean_text = normalize_text(
                contract.raw_text
            )

            if not clean_text.strip():
                raise ValueError(
                    "Normalized contract text is empty."
                )

            extraction = extract_clauses_and_summary(
                contract_text=clean_text,
                model_name=MODEL_NAME,
                few_shot=FEW_SHOT,
            )

            row = _build_success_row(
                contract=contract,
                extraction=extraction,
                clean_text=clean_text,
            )

            row_errors = _validate_success_row(
                row
            )

            if row_errors:
                raise ValueError(
                    " | ".join(
                        row_errors
                    )
                )

            rows_by_contract_id[
                contract_id
            ] = row

            _evaluate_successful_row(
                row,
                contract,
                evaluation_scores,
            )

            logger.info(
                "Successfully processed '%s'.",
                contract_id,
            )

        except Exception as error:
            logger.exception(
                "Contract processing failed for '%s'.",
                contract_id,
            )

            rows_by_contract_id[
                contract_id
            ] = _build_failure_row(
                contract=contract,
                error_message=str(error),
                processing_status="llm_processing_failed",
            )

        _save_checkpoint(
            rows_by_contract_id,
            contracts,
        )

    logger.info(
        "Step 3/4: Saving CSV, JSON, failure, and evaluation outputs."
    )

    ordered_results = [
        rows_by_contract_id[
            contract.contract_id
        ]
        for contract in contracts
    ]

    dataframe = pd.DataFrame(
        ordered_results
    )

    _atomic_write_csv(
        dataframe,
        RESULTS_CSV_PATH,
    )

    _atomic_write_json(
        ordered_results,
        RESULTS_JSON_PATH,
    )

    failures = [
        {
            "contract_id": row["contract_id"],
            "processing_status": row[
                "processing_status"
            ],
            "error_message": row[
                "error_message"
            ],
        }
        for row in ordered_results
        if row.get(
            "processing_status"
        ) != "success"
    ]

    if failures:
        _atomic_write_json(
            failures,
            FAILURES_PATH,
        )

    elif FAILURES_PATH.exists():
        FAILURES_PATH.unlink()

    if evaluation_scores:
        evaluation_summary = summarize_eval(
            evaluation_scores
        )

        _atomic_write_json(
            {
                "per_contract": evaluation_scores,
                "average_f1": evaluation_summary,
                "note": (
                    "Evaluation results depend on the available CUAD "
                    "proxy mappings. Confidentiality does not have a "
                    "standalone CUAD category and must be reviewed "
                    "separately."
                ),
            },
            EVALUATION_PATH,
        )

    elif EVALUATION_PATH.exists():
        EVALUATION_PATH.unlink()

    logger.info(
        "Step 4/4: Validating the final deliverables."
    )

    validation_report = _validate_final_results(
        rows=ordered_results,
        expected_row_count=NUM_CONTRACTS,
    )

    if validation_report["status"] != "pass":
        logger.error(
            "Pipeline completed with validation failures. "
            "Review '%s' and '%s'.",
            VALIDATION_PATH,
            FAILURES_PATH,
        )

        raise RuntimeError(
            "Final output validation failed. "
            "The generated files were preserved for debugging."
        )

    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()

    logger.info(
        "Pipeline completed successfully: %s/%s contracts.",
        len(ordered_results),
        NUM_CONTRACTS,
    )

    logger.info(
        "Results written to '%s' and '%s'.",
        RESULTS_CSV_PATH,
        RESULTS_JSON_PATH,
    )

    logger.info(
        "Validation report written to '%s'.",
        VALIDATION_PATH,
    )


if __name__ == "__main__":
    run_pipeline()