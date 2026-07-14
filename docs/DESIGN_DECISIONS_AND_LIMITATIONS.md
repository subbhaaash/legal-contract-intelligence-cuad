# Design Decisions and Limitations

This document records the main engineering decisions using:

**Problem → Risk → Decision → Implementation → Limitation**

## 1. Deterministic contract selection

**Problem:** A random subset can change between runs.

**Risk:** Evaluation and outputs become irreproducible.

**Decision:** Use a stable ordered subset of 50 contracts.

**Implementation:** The manifest records position, contract ID, normalized length and hash.

**Limitation:** The selected 50 contracts may not represent the full diversity of all CUAD contracts.

## 2. Direct PDF extraction

**Problem:** The assignment requires full text from PDFs.

**Risk:** PDF layouts can produce broken lines, repeated headers or empty text.

**Decision:** Use a dedicated PyMuPDF extraction layer.

**Implementation:** Extraction status is tracked; failed or empty extraction is not silently accepted.

**Limitation:** Image-only PDFs would require OCR, which is outside the submitted path.

## 3. Text normalization

**Problem:** PDF text contains formatting artifacts.

**Risk:** Artifacts reduce prompt quality and break source-grounding checks.

**Decision:** Normalize control characters, repeated spaces and common page markers while preserving content.

**Implementation:** `src/preprocessor.py`.

**Limitation:** Aggressive normalization can alter formatting-dependent legal meaning, so transformations remain conservative.

## 4. Defensive chunking

**Problem:** Contract sizes vary and model limits can change.

**Risk:** Oversized requests may fail or truncate.

**Decision:** Keep short contracts whole and chunk unusually long contracts on paragraph boundaries.

**Implementation:** Bounded paragraph-aware chunking.

**Limitation:** A clause can cross a chunk boundary.

**Improvement:** Add chunk overlap or section-aware boundary detection.

## 5. One structured extraction operation

**Problem:** Separate API calls for each clause and summary multiply cost and quota usage.

**Risk:** More requests, inconsistent context and higher failure probability.

**Decision:** Request structured outputs under a unified contract-level schema.

**Implementation:** `src/llm_extractor.py`.

**Limitation:** A malformed combined response can affect multiple fields at once.

## 6. Explicit `Not found`

**Problem:** A missing clause can be confused with extraction failure.

**Risk:** The system may fabricate adjacent legal language.

**Decision:** Represent absence explicitly.

**Implementation:** `found` plus `text: "Not found"`.

**Limitation:** Correctly deciding absence still depends on model or heuristic recall.

## 7. Verbatim grounding

**Problem:** LLMs can paraphrase or invent clause language.

**Risk:** Fabricated legal text is unacceptable.

**Decision:** Require non-empty excerpts to align with the source.

**Implementation:** Normalized substring checks, including separate checks for multiple excerpts.

**Limitation:** Grounding proves that text exists, not that it is the correct clause category.

## 8. Checkpoint reuse

**Problem:** Long runs can stop because of quota, network or process interruption.

**Risk:** Successful work is lost and repeated calls waste quota.

**Decision:** Reuse completed saved results.

**Implementation:** The recovery builder discovers the best available record by contract ID or position.

**Limitation:** Checkpoint schemas must remain compatible as code evolves.

## 9. Separate recovery builder

**Problem:** The live run did not complete before quota exhaustion.

**Risk:** The submission would remain incomplete.

**Decision:** Use a separate, auditable, no-network recovery build.

**Implementation:** `build_deadline_submission.py`.

**Limitation:** Recovery is not automatic inside the live request path. It is a separately invoked workflow.

## 10. Deterministic clause fallback

**Problem:** Missing LLM results still require complete deliverables.

**Risk:** A weak fallback may select irrelevant legal text.

**Decision:** Use weighted legal patterns plus source-grounded sentence windows.

**Implementation:** Clause-specific scoring and deduplication.

**Limitation:** Keyword-based relevance does not equal legal interpretation.

## 11. Extractive summary fallback

**Problem:** No complete saved LLM summaries were available for final packaging.

**Risk:** Fabricated abstractive summaries would be misleading.

**Decision:** Build 100–150 word summaries from source sentences.

**Implementation:** Purpose, obligation and risk sentence scoring.

**Limitation:** Extractive summaries may be less fluent and may join sentences from different sections.

## 12. Additional provenance columns

**Problem:** Reviewers need to know how each row was produced.

**Risk:** A mixed LLM/fallback dataset could otherwise appear misleading.

**Decision:** Include generation-mode metadata.

**Implementation:** `clause_generation_mode` and `summary_generation_mode`.

**Limitation:** These are additional columns beyond the five required fields, though the required fields remain present.

## 13. Why no vector database in the core path

**Problem:** Semantic retrieval can improve very large document search.

**Risk:** Adding retrieval without necessity increases complexity, dependencies and chunk-fragmentation risk.

**Decision:** Keep embeddings as an optional bonus capability rather than a mandatory core dependency.

**Implementation:** `src/embeddings_search.py`.

**Limitation:** Full-document processing may be less cost-efficient at larger scale.

## 14. Why no local LLM fallback was added during the deadline

**Problem:** Cloud quota was exhausted.

**Risk:** Introducing a new local model would require model selection, download, hardware testing, prompt adaptation and validation.

**Decision:** Use deterministic source-grounded recovery.

**Limitation:** The fallback is not generative.

## 15. Output safety

**Problem:** Public repositories can accidentally expose secrets or internal material.

**Risk:** API key leakage or prohibited text.

**Decision:** Exclude `.env`, include `.env.example`, scan package text, and keep only active source files.

**Implementation:** `.gitignore`, package sanitation and final audit.

**Limitation:** Repository descriptions and commit messages must still be checked manually.

## 16. Known limitations summary

- 36 clause rows use heuristic fallback.
- 50 summaries use extractive fallback.
- No lawyer reviewed the outputs.
- Grounding is not full semantic correctness.
- The complete 50-contract live LLM evaluation was not executed.
- OCR for image-only documents is not part of the final path.
- Automatic in-request failover is not implemented.
- Large-scale distributed execution is not implemented.

## 17. Prioritized next improvements

1. Run all 50 contracts with adequate live quota.
2. Build a manually reviewed evaluation sample.
3. Measure precision, recall and token F1 by clause.
4. Add section-aware chunk overlap.
5. Calibrate confidence scores.
6. Add bounded asynchronous workers and rate limiting.
7. Add a human-review queue.
8. Compare the configured cloud model, a local legal model and an extractive baseline.
9. Add structured cost, latency and error telemetry.
