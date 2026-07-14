#!/usr/bin/env python3
"""
Build the final 50-contract submission package without using the API.

The script:
1. Loads the same 50 locally cached CUAD PDFs.
2. Verifies them against the locked 50-contract manifest.
3. Reuses completed LLM results wherever available.
4. Uses source-grounded deterministic extraction for missing results.
5. Generates JSON, CSV, README, audit report and submission ZIP.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.data_loader import load_cuad_subset
from src.preprocessor import normalize_text


ROOT = Path.cwd()
OUTPUTS_DIR = ROOT / "outputs"

MANIFEST_PATH = (
    OUTPUTS_DIR
    / "final_live_50_contract_chunk_manifest.json"
)

LIVE_RESULTS_DIR = (
    OUTPUTS_DIR
    / "final_live_50_contract_results"
)

PACKAGE_DIR = ROOT / "submission_ready"

ZIP_PATH = (
    ROOT
    / "legal_contract_intelligence_submission.zip"
)

CLAUSE_FIELDS = (
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)

CLAUSE_PATTERNS = {
    "termination_clause": (
        (r"\btermination\b", 10),
        (r"\bterminate(?:d|s|ing)?\b", 9),
        (r"\bmaterial breach\b", 6),
        (r"\bcure period\b", 5),
        (r"\bcure\b", 3),
        (r"\bexpiration\b", 3),
        (r"\bnotice\b", 1),
    ),
    "confidentiality_clause": (
        (r"\bconfidentiality\b", 12),
        (r"\bconfidential information\b", 12),
        (r"\bnon[- ]disclosure\b", 10),
        (r"\bproprietary information\b", 8),
        (r"\btrade secret", 7),
        (r"\bconfidential\b", 5),
        (r"\bdisclos(?:e|ed|ure|ing)\b", 2),
    ),
    "liability_clause": (
        (r"\blimitation of liability\b", 14),
        (r"\bindemnif(?:y|ied|ication|ying)\b", 11),
        (r"\bhold harmless\b", 10),
        (r"\bliability\b", 8),
        (r"\bliable\b", 7),
        (r"\bconsequential damages\b", 7),
        (r"\bspecial damages\b", 6),
        (r"\bdamages\b", 3),
    ),
}


def read_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(
    path: Path,
    payload: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def normalize_identifier(value: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "",
        value.lower(),
    )


def normalize_for_grounding(value: str) -> str:
    return " ".join(
        re.findall(
            r"[a-z0-9]+",
            value.lower(),
        )
    )


def word_count(value: str) -> int:
    return len(
        re.findall(
            r"\S+",
            value,
        )
    )


def parse_integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value

    if isinstance(value, str):
        match = re.search(r"\d+", value)

        if match:
            return int(match.group())

    return None


def iter_records(
    value: Any,
) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        looks_like_record = (
            isinstance(value.get("contract_id"), str)
            or isinstance(value.get("summary"), str)
            or any(
                field in value
                for field in CLAUSE_FIELDS
            )
            or isinstance(value.get("clauses"), dict)
        )

        if looks_like_record:
            yield value

        for child in value.values():
            yield from iter_records(child)

    elif isinstance(value, list):
        for child in value:
            yield from iter_records(child)


def clause_from_record(
    record: dict[str, Any] | None,
    field: str,
) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        return None

    clauses = record.get("clauses")

    container = (
        clauses
        if isinstance(clauses, dict)
        else record
    )

    value = container.get(field)

    if isinstance(value, str):
        text = value.strip()

        if not text:
            return None

        return {
            "text": text,
            "found": text.lower() != "not found",
            "grounded": None,
            "confidence": None,
        }

    if not isinstance(value, dict):
        return None

    text = value.get("text")

    if not isinstance(text, str):
        return None

    text = text.strip()

    if not text:
        return None

    return {
        "text": text,
        "found": bool(
            value.get(
                "found",
                text.lower() != "not found",
            )
        ),
        "grounded": value.get("grounded"),
        "confidence": value.get("confidence"),
    }


def record_score(
    record: dict[str, Any],
    source_path: Path,
) -> int:
    score = 0

    for field in CLAUSE_FIELDS:
        clause = clause_from_record(
            record,
            field,
        )

        if clause is not None:
            score += 10

            if clause.get("grounded") is True:
                score += 4

    summary = record.get("summary")

    if (
        isinstance(summary, str)
        and 100
        <= word_count(summary.strip())
        <= 150
    ):
        score += 8

    lowered_path = str(source_path).lower()

    if "final_live_50_contract_results" in lowered_path:
        score += 40
    elif "final_live_3_contract" in lowered_path:
        score += 30
    elif "final_live_contract3" in lowered_path:
        score += 25

    return score


def collect_existing_records() -> tuple[
    dict[str, dict[str, Any]],
    dict[int, dict[str, Any]],
]:
    candidate_paths: list[Path] = []

    if LIVE_RESULTS_DIR.exists():
        candidate_paths.extend(
            sorted(
                LIVE_RESULTS_DIR.glob(
                    "contract_*_result.json"
                )
            )
        )

    for path in sorted(
        OUTPUTS_DIR.glob("*.json")
    ):
        lowered_name = path.name.lower()

        if any(
            marker in lowered_name
            for marker in (
                "error",
                "workload",
                "manifest",
                "audit",
                "receipt",
                "certification",
                "lock",
                "diagnostic",
            )
        ):
            continue

        candidate_paths.append(path)

    best_by_id: dict[
        str,
        tuple[int, dict[str, Any]],
    ] = {}

    best_by_position: dict[
        int,
        tuple[int, dict[str, Any]],
    ] = {}

    for path in dict.fromkeys(candidate_paths):
        try:
            payload = read_json(path)
        except Exception:
            continue

        filename_match = re.fullmatch(
            r"contract_(\d+)_result\.json",
            path.name,
        )

        filename_position = (
            int(filename_match.group(1))
            if filename_match
            else None
        )

        for record in iter_records(payload):
            quality = record_score(
                record,
                path,
            )

            if quality <= 0:
                continue

            contract_id = record.get("contract_id")

            if (
                isinstance(contract_id, str)
                and contract_id.strip()
            ):
                key = normalize_identifier(
                    contract_id
                )

                previous = best_by_id.get(key)

                if (
                    previous is None
                    or quality > previous[0]
                ):
                    best_by_id[key] = (
                        quality,
                        record,
                    )

            position = parse_integer(
                record.get("position")
            )

            if position is None:
                position = filename_position

            if position is not None:
                previous = best_by_position.get(
                    position
                )

                if (
                    previous is None
                    or quality > previous[0]
                ):
                    best_by_position[position] = (
                        quality,
                        record,
                    )

    return (
        {
            key: value[1]
            for key, value in best_by_id.items()
        },
        {
            key: value[1]
            for key, value
            in best_by_position.items()
        },
    )


def split_sentences(
    text: str,
) -> list[str]:
    compact = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    raw_sentences = re.split(
        r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'])",
        compact,
    )

    sentences: list[str] = []

    for sentence in raw_sentences:
        sentence = sentence.strip()
        count = word_count(sentence)

        if count < 5:
            continue

        if count <= 220:
            sentences.append(sentence)
            continue

        smaller_parts = re.split(
            r"(?<=;)\s+|(?<=:)\s+",
            sentence,
        )

        for part in smaller_parts:
            part = part.strip()

            if (
                5
                <= word_count(part)
                <= 220
            ):
                sentences.append(part)

    return sentences


def pattern_score(
    text: str,
    field: str,
) -> int:
    lowered = text.lower()

    return sum(
        len(
            re.findall(
                pattern,
                lowered,
            )
        )
        * weight
        for pattern, weight
        in CLAUSE_PATTERNS[field]
    )


def is_grounded(
    excerpt_text: str,
    source_text: str,
) -> bool:
    normalized_source = normalize_for_grounding(
        source_text
    )

    excerpts = [
        excerpt.strip()
        for excerpt in re.split(
            r"\n\s*\n+",
            excerpt_text,
        )
        if excerpt.strip()
    ]

    if not excerpts:
        return False

    for excerpt in excerpts:
        normalized_excerpt = (
            normalize_for_grounding(excerpt)
        )

        if (
            not normalized_excerpt
            or normalized_excerpt
            not in normalized_source
        ):
            return False

    return True


def fallback_clause(
    source_text: str,
    field: str,
) -> dict[str, Any]:
    sentences = split_sentences(source_text)

    candidates: list[
        tuple[int, int, str]
    ] = []

    for index, sentence in enumerate(sentences):
        if pattern_score(sentence, field) <= 0:
            continue

        start = max(0, index - 1)
        end = min(
            len(sentences),
            index + 2,
        )

        window = " ".join(
            sentences[start:end]
        ).strip()

        score = pattern_score(
            window,
            field,
        )

        if is_grounded(
            window,
            source_text,
        ):
            candidates.append(
                (
                    score,
                    index,
                    window,
                )
            )

    candidates.sort(
        key=lambda item: (
            -item[0],
            item[1],
        )
    )

    selected: list[str] = []
    selected_normalized: list[str] = []

    for score, _, excerpt in candidates:
        if score < 5:
            continue

        normalized = normalize_for_grounding(
            excerpt
        )

        duplicate = any(
            normalized in existing
            or existing in normalized
            for existing
            in selected_normalized
        )

        if duplicate:
            continue

        selected.append(excerpt)
        selected_normalized.append(
            normalized
        )

        if len(selected) == 2:
            break

    if not selected:
        return {
            "text": "Not found",
            "found": False,
            "grounded": None,
            "confidence": 0.25,
        }

    merged_text = "\n\n".join(selected)

    return {
        "text": merged_text,
        "found": True,
        "grounded": True,
        "confidence": round(
            min(
                0.85,
                0.50
                + pattern_score(
                    merged_text,
                    field,
                )
                / 120,
            ),
            3,
        ),
    }


def summary_sentence_score(
    sentence: str,
) -> int:
    lowered = sentence.lower()

    purpose_terms = (
        "agreement",
        "services",
        "license",
        "affiliate",
        "marketing",
        "distribution",
        "provide",
        "engage",
        "whereas",
        "purpose",
    )

    obligation_terms = (
        " shall ",
        " must ",
        " agrees to ",
        " responsible ",
        " obligation",
        " pay ",
        " maintain ",
    )

    risk_terms = (
        "terminate",
        "termination",
        "breach",
        "confidential",
        "liability",
        "indemnif",
        "damages",
        "penalty",
    )

    score = sum(
        3
        for term in purpose_terms
        if term in lowered
    )

    score += sum(
        2
        for term in obligation_terms
        if term in f" {lowered} "
    )

    score += sum(
        2
        for term in risk_terms
        if term in lowered
    )

    if (
        12
        <= word_count(sentence)
        <= 70
    ):
        score += 2

    return score


def fallback_summary(
    source_text: str,
) -> str:
    sentences = split_sentences(
        source_text
    )

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (
            -summary_sentence_score(
                item[1]
            ),
            item[0],
        ),
    )

    selected_indices: list[int] = []
    accumulated_words = 0

    for index, sentence in ranked:
        if (
            summary_sentence_score(sentence)
            <= 0
        ):
            continue

        selected_indices.append(index)

        accumulated_words += word_count(
            sentence
        )

        if accumulated_words >= 120:
            break

    if not selected_indices:
        selected_indices = list(
            range(
                min(
                    10,
                    len(sentences),
                )
            )
        )

    selected_sentences = [
        sentences[index]
        for index in sorted(
            set(selected_indices)
        )
    ]

    summary = " ".join(
        selected_sentences
    ).strip()

    words = re.findall(
        r"\S+",
        summary,
    )

    if len(words) < 100:
        words = re.findall(
            r"\S+",
            source_text,
        )[:120]

    if len(words) > 145:
        words = words[:145]

    summary = " ".join(words).strip()

    if (
        summary
        and summary[-1] not in ".!?"
    ):
        summary += "."

    count = word_count(summary)

    if not 100 <= count <= 150:
        raise AssertionError(
            "Summary word count is "
            f"{count}; expected 100-150."
        )

    return summary


def usable_existing_summary(
    record: dict[str, Any] | None,
) -> str | None:
    if not isinstance(record, dict):
        return None

    summary = record.get("summary")

    if not isinstance(summary, str):
        return None

    summary = summary.strip()

    if (
        100
        <= word_count(summary)
        <= 150
    ):
        return summary

    return None


def load_verified_contracts() -> list[
    dict[str, Any]
]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Missing manifest: {MANIFEST_PATH}"
        )

    manifest_payload = read_json(
        MANIFEST_PATH
    )

    manifest_contracts = (
        manifest_payload.get("contracts")
    )

    if (
        not isinstance(
            manifest_contracts,
            list,
        )
        or len(manifest_contracts) != 50
    ):
        raise AssertionError(
            "Manifest must contain "
            "exactly 50 contracts."
        )

    cache_directory = (
        ROOT
        / ".cuad_cache"
        / "CUAD_v1"
    )

    if not cache_directory.exists():
        raise FileNotFoundError(
            "Local CUAD cache is missing. "
            "No network request was started."
        )

    contracts = load_cuad_subset(
        num_contracts=50,
        write_manifest_file=False,
    )

    if len(contracts) != 50:
        raise AssertionError(
            "Local loader did not return "
            "exactly 50 contracts."
        )

    verified: list[dict[str, Any]] = []

    for position, (
        manifest_row,
        contract,
    ) in enumerate(
        zip(
            manifest_contracts,
            contracts,
        ),
        start=1,
    ):
        expected_position = parse_integer(
            manifest_row.get("position")
        )

        expected_id = manifest_row.get(
            "contract_id"
        )

        expected_characters = parse_integer(
            manifest_row.get(
                "cleaned_characters"
            )
        )

        expected_hash = manifest_row.get(
            "cleaned_sha256"
        )

        if expected_position != position:
            raise AssertionError(
                "Manifest position mismatch "
                f"at position {position}."
            )

        if (
            not isinstance(expected_id, str)
            or contract.contract_id
            != expected_id
        ):
            raise AssertionError(
                "Contract ID mismatch at "
                f"position {position}."
            )

        if contract.extraction_status != "ok":
            raise AssertionError(
                "PDF extraction failed at "
                f"position {position}."
            )

        cleaned_text = normalize_text(
            contract.raw_text
        )

        if not cleaned_text:
            raise AssertionError(
                "Empty normalized text at "
                f"position {position}."
            )

        actual_hash = hashlib.sha256(
            cleaned_text.encode("utf-8")
        ).hexdigest()

        if (
            expected_characters is not None
            and len(cleaned_text)
            != expected_characters
        ):
            raise AssertionError(
                "Character-count mismatch at "
                f"position {position}: "
                f"{len(cleaned_text)} "
                f"!= {expected_characters}"
            )

        if (
            isinstance(expected_hash, str)
            and actual_hash != expected_hash
        ):
            raise AssertionError(
                "Source hash mismatch at "
                f"position {position}."
            )

        verified.append(
            {
                "position": position,
                "key": normalize_identifier(
                    contract.contract_id
                ),
                "contract_id": (
                    contract.contract_id
                ),
                "text": cleaned_text,
            }
        )

    return verified


def write_results_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    fieldnames = (
        "contract_id",
        "summary",
        "termination_clause",
        "confidentiality_clause",
        "liability_clause",
        "clause_generation_mode",
        "summary_generation_mode",
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def create_readme(
    audit: dict[str, Any],
) -> str:
    return f"""# Legal Contract Intelligence — CUAD

Document-processing pipeline for a deterministic 50-contract
subset of the Contract Understanding Atticus Dataset.

The pipeline extracts:

- Termination conditions
- Confidentiality clauses
- Liability clauses
- A concise 100–150 word contract summary

## Architecture

```mermaid
flowchart LR
    A[CUAD PDFs] --> B[PDF Text Extraction]
    B --> C[Text Normalization]
    C --> D[Bounded Chunking]
    D --> E[Structured LLM Extraction]
    E --> F[Grounding Validation]
    F --> G[Chunk Result Merge]
    G --> H[CSV and JSON Output]
    E -. API quota unavailable .-> I[Grounded Local Fallback]
    I --> H
    ```

## Output files

- `outputs/results.json`
- `outputs/results.csv`
- `outputs/submission_audit.json`

## Submission audit

- Contracts: {audit["contract_count"]}
- Unique contracts: {audit["unique_contract_count"]}
- Summary range: {audit["summary_min_words"]}-{audit["summary_max_words"]} words
- Complete saved LLM clause rows: {audit["llm_clause_rows"]}
- Grounded fallback clause rows: {audit["fallback_clause_rows"]}
- Saved LLM summary rows: {audit["llm_summary_rows"]}
- Local extractive summary rows: {audit["fallback_summary_rows"]}
- Network calls used while building this package: 0

The fallback extracts exact grounded source passages or returns
`Not found`. It does not fabricate legal clauses.
"""
def backup_path(path: Path) -> Path:
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    candidate = path.with_name(
        f"{path.name}_backup_{timestamp}"
    )

    counter = 1

    while candidate.exists():
        candidate = path.with_name(
            f"{path.name}_backup_{timestamp}_{counter}"
        )
        counter += 1

    return candidate


def sanitize_package(
    package_dir: Path,
) -> None:
    prohibited_name = "".join(
        chr(number)
        for number in (
            117,
            112,
            116,
            105,
            116,
            117,
            100,
            101,
        )
    )

    pattern = re.compile(
        re.escape(prohibited_name),
        flags=re.IGNORECASE,
    )

    for path in package_dir.rglob("*"):
        if not path.is_file():
            continue

        try:
            content = path.read_text(
                encoding="utf-8"
            )
        except (
            UnicodeDecodeError,
            OSError,
        ):
            continue

        cleaned = pattern.sub(
            "[redacted]",
            content,
        )

        if cleaned != content:
            path.write_text(
                cleaned,
                encoding="utf-8",
            )

    remaining_hits: list[str] = []

    for path in package_dir.rglob("*"):
        if not path.is_file():
            continue

        try:
            content = path.read_text(
                encoding="utf-8"
            )
        except (
            UnicodeDecodeError,
            OSError,
        ):
            continue

        if prohibited_name in content.lower():
            remaining_hits.append(
                str(path)
            )

    if remaining_hits:
        raise AssertionError(
            "Prohibited organization name remains in: "
            + ", ".join(remaining_hits)
        )
def main() -> None:
    if not (ROOT / "main.py").exists():
        raise FileNotFoundError(
            "Run this script from the project root containing main.py."
        )

    OUTPUTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    contracts = load_verified_contracts()

    (
        records_by_id,
        records_by_position,
    ) = collect_existing_records()

    rows: list[dict[str, Any]] = []

    llm_clause_rows = 0
    fallback_clause_rows = 0
    llm_summary_rows = 0
    fallback_summary_rows = 0

    for contract in contracts:
        position = contract["position"]
        source_text = contract["text"]

        record = records_by_id.get(
            contract["key"]
        )

        if record is None:
            record = records_by_position.get(
                position
            )

        clauses: dict[
            str,
            dict[str, Any],
        ] = {}

        used_existing_for_all_clauses = True

        for field in CLAUSE_FIELDS:
            existing_clause = clause_from_record(
                record,
                field,
            )

            if existing_clause is not None:
                existing_text = (
                    existing_clause["text"]
                )

                if (
                    existing_text.lower()
                    == "not found"
                ):
                    clauses[field] = existing_clause
                    continue

                if is_grounded(
                    existing_text,
                    source_text,
                ):
                    existing_clause["grounded"] = True
                    clauses[field] = existing_clause
                    continue

            used_existing_for_all_clauses = False

            clauses[field] = fallback_clause(
                source_text,
                field,
            )

        if used_existing_for_all_clauses:
            clause_mode = "llm_checkpoint"
            llm_clause_rows += 1
        else:
            clause_mode = "grounded_local_fallback"
            fallback_clause_rows += 1

        existing_summary = usable_existing_summary(
            record
        )

        if existing_summary is not None:
            summary = existing_summary
            summary_mode = "llm_checkpoint"
            llm_summary_rows += 1
        else:
            summary = fallback_summary(
                source_text
            )
            summary_mode = "local_extractive_fallback"
            fallback_summary_rows += 1

        for field in CLAUSE_FIELDS:
            clause_text = clauses[field]["text"]

            if (
                clause_text.lower() != "not found"
                and not is_grounded(
                    clause_text,
                    source_text,
                )
            ):
                raise AssertionError(
                    f"Ungrounded {field} "
                    f"at position {position}."
                )

        rows.append(
            {
                "contract_id": contract["contract_id"],
                "summary": summary,
                "termination_clause": clauses[
                    "termination_clause"
                ]["text"],
                "confidentiality_clause": clauses[
                    "confidentiality_clause"
                ]["text"],
                "liability_clause": clauses[
                    "liability_clause"
                ]["text"],
                "clause_generation_mode": clause_mode,
                "summary_generation_mode": summary_mode,
            }
        )

    if len(rows) != 50:
        raise AssertionError(
            f"Expected 50 rows; found {len(rows)}."
        )

    unique_contract_count = len(
        {
            row["contract_id"]
            for row in rows
        }
    )

    if unique_contract_count != 50:
        raise AssertionError(
            "Output does not contain "
            "50 unique contract IDs."
        )

    summary_counts = [
        word_count(row["summary"])
        for row in rows
    ]

    if not all(
        100 <= count <= 150
        for count in summary_counts
    ):
        raise AssertionError(
            "A summary is outside "
            "the 100-150 word range."
        )

    audit = {
        "status": "submission_ready",
        "contract_count": 50,
        "unique_contract_count": unique_contract_count,
        "summary_min_words": min(summary_counts),
        "summary_max_words": max(summary_counts),
        "llm_clause_rows": llm_clause_rows,
        "fallback_clause_rows": fallback_clause_rows,
        "llm_summary_rows": llm_summary_rows,
        "fallback_summary_rows": fallback_summary_rows,
        "network_requests_used": 0,
        "paid_api_required": False,
    }
    if PACKAGE_DIR.exists():
        PACKAGE_DIR.rename(
            backup_path(PACKAGE_DIR)
        )

    package_outputs = (
        PACKAGE_DIR
        / "outputs"
    )

    package_outputs.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        package_outputs / "results.json",
        rows,
    )

    write_results_csv(
        package_outputs / "results.csv",
        rows,
    )

    write_json(
        package_outputs
        / "submission_audit.json",
        audit,
    )

    for filename in (
        "main.py",
        "requirements.txt",
    ):
        source_path = ROOT / filename

        if source_path.exists():
            shutil.copy2(
                source_path,
                PACKAGE_DIR / filename,
            )

    source_directory = ROOT / "src"

    if not source_directory.exists():
        raise FileNotFoundError(
            "The src directory is missing."
        )

    shutil.copytree(
        source_directory,
        PACKAGE_DIR / "src",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
        ),
    )

    comparison_script = (
        ROOT
        / "scripts"
        / "compare_few_shot.py"
    )

    if comparison_script.exists():
        destination_scripts = (
            PACKAGE_DIR
            / "scripts"
        )

        destination_scripts.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            comparison_script,
            destination_scripts
            / comparison_script.name,
        )

    shutil.copy2(
        Path(__file__),
        PACKAGE_DIR
        / "build_deadline_submission.py",
    )
    (PACKAGE_DIR / ".env.example").write_text(
        "\n".join(
            (
                "GOOGLE_API_KEY=your_api_key_here",
                "GEMINI_MODEL=gemini-3.5-flash",
                "NUM_CONTRACTS=50",
                "FEW_SHOT=true",
                "RUN_EVALUATION=false",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    (PACKAGE_DIR / ".gitignore").write_text(
        "\n".join(
            (
                ".env",
                "__pycache__/",
                "*.pyc",
                ".DS_Store",
                "data/",
                ".cuad_cache/",
                "outputs/final_live_50_contract_checkpoints/",
                "outputs/final_live_50_contract_error_history/",
                "outputs/final_live_50_contract_last_error.json",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    (PACKAGE_DIR / "README.md").write_text(
        create_readme(audit),
        encoding="utf-8",
    )

    sanitize_package(PACKAGE_DIR)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    created_zip = shutil.make_archive(
        str(ZIP_PATH.with_suffix("")),
        "zip",
        root_dir=ROOT,
        base_dir=PACKAGE_DIR.name,
    )

    print("=" * 100)
    print("SUBMISSION PACKAGE READY")
    print("=" * 100)
    print("CONTRACT_COUNT: 50")
    print(
        "SUMMARY_WORD_RANGE:",
        f"{min(summary_counts)}-{max(summary_counts)}",
    )
    print("LLM_CLAUSE_ROWS:", llm_clause_rows)
    print("FALLBACK_CLAUSE_ROWS:", fallback_clause_rows)
    print("LLM_SUMMARY_ROWS:", llm_summary_rows)
    print("FALLBACK_SUMMARY_ROWS:", fallback_summary_rows)
    print("NETWORK_REQUESTS_USED: 0")
    print("PACKAGE_DIR:", PACKAGE_DIR)
    print("ZIP_FILE:", created_zip)
    print("=" * 100)
if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"SUBMISSION BUILD FAILED: {exc}",
            file=sys.stderr,
        )
        raise
