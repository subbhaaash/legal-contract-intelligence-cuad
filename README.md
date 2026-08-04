# Legal Contract Intelligence — CUAD(Uptitude AI Developer Intern Screening Assignment)

A reproducible document-processing pipeline for a deterministic subset of 50 contracts from the Contract Understanding Atticus Dataset (CUAD). The project extracts three legally important clause categories and produces a concise 100–150 word summary for each contract.

## What the pipeline produces

Each output row contains:

- `contract_id`
- `summary`
- `termination_clause`
- `confidentiality_clause`
- `liability_clause`

The submitted output also includes two provenance columns:

- `clause_generation_mode`
- `summary_generation_mode`

These fields make it clear whether a value came from a saved LLM checkpoint or from the deterministic recovery path.

## Architecture

```mermaid
flowchart TD
    A[CUAD PDF contracts] --> B[PDF text extraction]
    B --> C[Text normalization]
    C --> D[Defensive paragraph-aware chunking]

    D --> E[Structured LLM extraction]
    E --> F[Schema validation]
    F --> G[Verbatim grounding validation]
    G --> H[Chunk merge and deduplication]
    H --> I[100-150 word summary]
    I --> J[CSV and JSON outputs]

    K[Saved LLM checkpoints] --> L[Recovery builder]
    C --> L
    L --> M[Deterministic source-grounded clause fallback]
    L --> N[Local extractive summary fallback]
    M --> O[Submission audit]
    N --> O
    O --> J
```

The live LLM path and the recovery path are documented separately. The recovery builder is a separate no-network packaging workflow; it is not presented as an automatic in-request failover.

## Repository structure

```text
.
├── main.py
├── build_deadline_submission.py
├── requirements.txt
├── .env.example
├── .gitignore
├── outputs/
│   ├── results.csv
│   ├── results.json
│   └── submission_audit.json
├── scripts/
│   └── compare_few_shot.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── pdf_extractor.py
│   ├── preprocessor.py
│   ├── llm_extractor.py
│   ├── evaluate.py
│   └── embeddings_search.py
└── docs/
    ├── ARCHITECTURE_AND_DATA_FLOW.md
    ├── DESIGN_DECISIONS_AND_LIMITATIONS.md
    └── FAILURE_RECOVERY_AND_AUDIT.md
```

## End-to-end processing flow

1. Load a deterministic 50-contract CUAD subset.
2. Extract full text from each PDF.
3. Normalize whitespace, control characters and common page artifacts.
4. Split unusually long contracts on paragraph boundaries.
5. Request structured clause extraction and summarization from the configured LLM.
6. Validate the response schema.
7. Check that non-empty clause excerpts are present in the normalized source text.
8. Merge and deduplicate chunk-level clause results.
9. Enforce the 100–150 word summary requirement.
10. Save CSV and JSON outputs.

## Structured extraction contract

The LLM path represents each clause using a structured object similar to:

```json
{
  "text": "verbatim clause excerpt or Not found",
  "found": true,
  "confidence": 0.92,
  "grounded": true
}
```

Important rules:

- A missing clause is returned as `Not found`.
- A non-empty clause is accepted only when it can be aligned to the source text.
- Grounding verifies source presence; it does not by itself prove complete legal classification correctness.
- Confidence is model- or heuristic-derived metadata, not a legal certainty score.

## Deterministic 50-contract selection

The same stable subset is used across runs. The recovery builder verifies:

- contract position,
- contract identifier,
- normalized character count,
- SHA-256 hash of normalized text.

This prevents silent changes in input order or source content during packaging.

## Handling long contracts

The preprocessor applies paragraph-aware defensive chunking. Each chunk is processed independently, then clause excerpts are merged and deduplicated. Chunking is used as a safety mechanism rather than assuming that every contract will always fit comfortably inside the active model configuration.

## Grounding and hallucination control

For every non-empty extracted clause:

1. Normalize the candidate excerpt.
2. Normalize the source contract.
3. Verify that each returned excerpt is present in the source.
4. Reject ungrounded text instead of trusting it.
5. Preserve `Not found` when no acceptable evidence exists.

This is a provenance check. A future production version should also include legal-category evaluation and human review.

## Setup

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add a valid API key to `.env`.

## Run the primary LLM pipeline

```bash
python main.py
```

This path is intended to:

- load and preprocess contracts,
- call the configured LLM,
- extract structured clauses,
- generate summaries,
- run grounding checks,
- optionally run evaluation,
- save outputs.

## Rebuild the submitted package without network calls

```bash
python build_deadline_submission.py
```

This recovery command:

- reloads locally cached contracts,
- verifies them against the locked manifest,
- reuses valid saved LLM results,
- fills missing fields with deterministic source-grounded extraction,
- creates the final CSV, JSON and audit files,
- produces a ZIP package.

## Final submitted run audit

| Metric | Result |
|---|---:|
| Contracts | 50 |
| Unique contract IDs | 50 |
| Summary word range | 105–145 |
| Complete saved LLM clause rows | 14 |
| Grounded fallback clause rows | 36 |
| Saved LLM summary rows | 0 |
| Local extractive summary rows | 50 |
| Network requests during package build | 0 |

The repository does **not** claim that all 50 rows were generated live by the LLM.

## Why a recovery path was used

The live run reached the public API quota before the complete 50-contract execution finished. Instead of discarding completed work, presenting incomplete rows as complete, or inventing missing LLM outputs, the project reused verified checkpoints and generated missing values with a deterministic, source-grounded fallback.

See [Failure Recovery and Audit](docs/FAILURE_RECOVERY_AND_AUDIT.md) for the exact distinction between the live path and the recovery path.

## Evaluation

The repository includes:

- token-overlap evaluation utilities,
- grounding checks,
- found/not-found tracking,
- summary word-count validation,
- an optional zero-shot versus few-shot comparison script.

Any metric should only be reported after its corresponding evaluation file has been generated. No unexecuted score is claimed in this README.

## Optional semantic search

`src/embeddings_search.py` contains the optional semantic-search capability. It is treated as a bonus feature and is not represented as part of the final recovery output unless explicitly executed.

## Limitations

- Thirty-six clause rows use a deterministic heuristic fallback.
- All 50 submitted summaries are extractive rather than LLM-abstractive.
- Keyword-weighted extraction may miss legally relevant language expressed without expected terminology.
- Source grounding confirms textual provenance, not complete legal interpretation.
- The output has not been reviewed by a lawyer.
- This project is an information-extraction exercise and does not provide legal advice.
- A complete high-quota live run would be needed to compare LLM-only and fallback quality across all 50 contracts.

## What would happen with sufficient API quota

With sufficient quota, the same deterministic 50-contract subset would be processed through the full live path:

1. Process every contract chunk with structured LLM extraction.
2. Validate every response.
3. Reject or retry malformed and ungrounded results.
4. Save each successful chunk immediately.
5. Merge chunk-level clauses.
6. Generate a 100–150 word LLM summary per contract.
7. Run evaluation and few-shot comparison.
8. Produce final outputs with zero fallback rows.

That is the intended full execution path, not a claim about the submitted run.

## Further documentation

- [Architecture and Data Flow](docs/ARCHITECTURE_AND_DATA_FLOW.md)
- [Design Decisions and Limitations](docs/DESIGN_DECISIONS_AND_LIMITATIONS.md)
- [Failure Recovery and Audit](docs/FAILURE_RECOVERY_AND_AUDIT.md)
