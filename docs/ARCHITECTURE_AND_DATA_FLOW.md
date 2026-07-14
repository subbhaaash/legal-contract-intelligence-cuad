# Architecture and Data Flow

## 1. Objective

The system processes 50 CUAD contracts and returns:

- termination conditions,
- confidentiality clauses,
- liability clauses,
- a 100–150 word summary.

The architecture separates document ingestion, preprocessing, LLM extraction, validation, evaluation and packaging.

## 2. Component responsibilities

### `main.py`

Primary orchestration entry point. It coordinates environment configuration, contract loading, preprocessing, LLM extraction, result aggregation, optional evaluation and output writing.

### `src/data_loader.py`

Defines the stable interface for loading the deterministic contract subset. It keeps dataset access separate from orchestration logic.

### `src/pdf_extractor.py`

Extracts text from PDF files using PyMuPDF. The extraction layer reports success or failure instead of silently returning unusable content.

### `src/preprocessor.py`

Responsible for control-character removal, whitespace normalization, common page-artifact cleanup, paragraph-aware chunking and bounded text sizes.

### `src/llm_extractor.py`

Implements prompt construction, structured response parsing, clause schema handling, grounding validation, chunk-level merge logic and summary constraints.

### `src/evaluate.py`

Contains evaluation utilities for comparing extracted values against available CUAD labels. Evaluation is reported only when actually executed.

### `src/embeddings_search.py`

Optional semantic-search implementation for bonus functionality.

### `scripts/compare_few_shot.py`

Compares zero-shot and few-shot prompting under the configured evaluation setup.

### `build_deadline_submission.py`

Separate recovery and packaging workflow. It reads the locked manifest, reloads the same local PDF subset, verifies identifiers, character counts and hashes, reuses completed LLM records, fills missing values with grounded deterministic extraction, and writes final outputs.

## 3. Primary live path

```mermaid
sequenceDiagram
    participant M as main.py
    participant D as Data Loader
    participant P as PDF/Preprocessor
    participant L as LLM Extractor
    participant V as Validator
    participant O as Output Writer

    M->>D: Load deterministic 50-contract subset
    D-->>M: Contract records
    M->>P: Extract and normalize text
    P-->>M: Clean text and bounded chunks
    loop Each chunk
        M->>L: Structured extraction request
        L-->>V: Clause objects and summary candidate
        V-->>M: Accepted, rejected or retryable result
    end
    M->>M: Merge and deduplicate chunk outputs
    M->>O: Save CSV and JSON
```

## 4. Recovery path

The recovery path is intentionally separate from the live request path.

```mermaid
sequenceDiagram
    participant B as Recovery Builder
    participant C as Local CUAD Cache
    participant M as Locked Manifest
    participant R as Saved Results
    participant F as Grounded Fallback
    participant O as Submission Outputs

    B->>M: Read 50-contract manifest
    B->>C: Reload local PDFs
    B->>B: Verify IDs, character counts and hashes
    B->>R: Discover valid saved LLM records
    B->>F: Fill missing clause and summary fields
    F-->>B: Source-grounded values
    B->>O: Write JSON, CSV and audit
```

## 5. Input consistency

The recovery builder verifies:

- position,
- contract ID,
- extraction status,
- normalized character count,
- normalized SHA-256 hash.

A mismatch fails closed.

## 6. Clause extraction schema

```json
{
  "text": "string",
  "found": true,
  "confidence": 0.0,
  "grounded": true
}
```

- `text`: extracted source passage or `Not found`.
- `found`: explicit presence or absence signal.
- `confidence`: model- or heuristic-derived metadata.
- `grounded`: whether the returned text can be aligned to the normalized source.

## 7. Chunking strategy

Contracts remain whole when they are below the configured defensive limit. Longer contracts are split on paragraph boundaries.

Why paragraph boundaries:

- less semantic fragmentation than fixed slicing,
- better preservation of section context,
- simpler reconstruction,
- easier clause-level grounding.

### Chunk merge

1. Collect candidate excerpts.
2. Normalize each excerpt.
3. Remove empty values.
4. Remove duplicate and contained duplicate values.
5. Preserve distinct grounded passages.
6. Combine accepted excerpts.

## 8. Deterministic fallback extraction

### Clause fallback

1. Split normalized text into sentence-like units.
2. Score sentences and nearby windows using weighted legal terms.
3. Rank candidate windows.
4. Remove duplicate or contained candidates.
5. Accept only windows that occur in the source.
6. Return up to two excerpts or `Not found`.

### Summary fallback

1. Score sentences for purpose, obligations and risk.
2. Select high-information sentences.
3. Restore document order.
4. Constrain output to 100–150 words.
5. Use source text only.

## 9. Checkpointing

Saved results prevent successful calls from being repeated after interruption or quota exhaustion.

A robust live implementation should checkpoint after every successful chunk so that progress survives process restarts, quota is not wasted and multi-chunk contracts can resume.

## 10. Error policy

The system prefers explicit failure over silent corruption.

Examples:

- missing manifest → stop,
- wrong contract count → stop,
- source hash mismatch → stop,
- empty extracted text → stop,
- ungrounded non-empty clause → reject,
- summary outside 100–150 words → stop,
- missing source directory → stop.

## 11. Scaling considerations

For a larger corpus, the next architecture would add:

- bounded asynchronous concurrency,
- queue-based workers,
- per-model rate limiting,
- exponential backoff with jitter,
- idempotent job identifiers,
- persistent checkpoint storage,
- structured observability,
- cost and token accounting,
- human-review queues for low-confidence outputs.

The current repository demonstrates the processing contracts and validation behavior without claiming distributed production scale.
