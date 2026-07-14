# Failure Recovery and Final Audit

## 1. What happened

The live 50-contract run did not finish because the public API quota was exhausted. An HTTP 429 quota response was preserved in the run artifacts.

At the recovery point, the working state showed:

- 50 contracts in the locked manifest,
- 13 completed raw chunk checkpoints,
- 11 completed contract-level result files,
- one preserved quota error receipt.

The difference between raw chunk checkpoints and completed contract results is expected when some contracts contain multiple chunks. A contract-level result is only complete after its required chunks are available.

## 2. What was preserved

The following work survived interruption and machine restart:

- locked 50-contract manifest,
- locally cached CUAD PDFs,
- raw successful LLM responses,
- completed contract-level results,
- error receipt,
- source files.

No completed checkpoint needed to be discarded.

## 3. Recovery decision

### Option A — Claim the partial live run as complete

Rejected because it would be inaccurate.

### Option B — Fabricate or manually invent missing LLM outputs

Rejected because legal extraction requires traceable source evidence.

### Option C — Reuse valid checkpoints and generate deterministic grounded fallbacks

Selected because it produced a complete, auditable and reproducible package without misrepresenting provenance.

## 4. Recovery builder behavior

`build_deadline_submission.py`:

1. Loads the locked 50-contract manifest.
2. Reloads the same 50 locally cached PDF contracts.
3. Normalizes each contract using the active preprocessor.
4. Verifies position, contract ID, extraction status, normalized character count and normalized SHA-256 hash.
5. Discovers the strongest available saved record per contract.
6. Reuses saved clauses only when valid and grounded.
7. Fills missing clauses with deterministic source-grounded extraction.
8. Reuses a saved summary only when it satisfies the 100–150 word constraint.
9. Otherwise builds a local extractive summary.
10. Validates 50 rows, 50 unique IDs, summary limits and grounding.
11. Writes CSV, JSON and audit metadata.
12. Builds the final ZIP without network calls.

## 5. Final measured audit

| Metric | Value |
|---|---:|
| Contract rows in JSON | 50 |
| Contract rows in CSV | 50 |
| Unique contract IDs | 50 |
| Summary minimum | 105 words |
| Summary maximum | 145 words |
| Complete saved LLM clause rows | 14 |
| Grounded fallback clause rows | 36 |
| Saved LLM summary rows | 0 |
| Local extractive summary rows | 50 |
| Network calls during package build | 0 |
| `.env` included | No |
| Prohibited-name hits | 0 |

## 6. Interpretation of the 14/36 split

### 14 LLM clause rows

All three required clause fields for these rows were available from reusable saved records and passed acceptance checks.

### 36 fallback clause rows

At least one required clause field was missing, unusable or ungrounded, so the row is marked as using the grounded local fallback.

The row-level mode is conservative: even when one or two fields came from checkpoints, the row is categorized as fallback when the complete clause set was not reusable.

## 7. Why all summaries are marked as fallback

No saved summary satisfied the final recovery builder's acceptance conditions for reuse across the submitted rows. Therefore all 50 summaries were generated through the deterministic extractive path.

This is disclosed directly rather than presented as live LLM summarization.

## 8. What the audit does not prove

The audit proves:

- row completeness,
- uniqueness,
- word-count compliance,
- source grounding for non-empty excerpts,
- absence of `.env`,
- absence of the prohibited organization name,
- zero network use during recovery packaging.

It does not prove:

- perfect legal accuracy,
- lawyer approval,
- full semantic correctness,
- complete live LLM execution,
- production-scale performance.

## 9. Full-quota execution plan

With sufficient quota, the next run would:

1. start from the same deterministic manifest,
2. process every required chunk through the live LLM,
3. checkpoint each successful response immediately,
4. retry only bounded transient failures,
5. fail closed on malformed or ungrounded responses,
6. merge complete chunk results,
7. create an LLM summary per contract,
8. run evaluation,
9. compare few-shot and zero-shot prompting,
10. produce a final audit with 50 LLM clause rows, 50 LLM summary rows and 0 fallback rows.

This is the intended target state, not a claim about the submitted package.
