"""
embeddings_search.py
---------------------
BONUS FEATURE: semantic search over extracted clauses.

After extraction, we have up to 150 clause snippets (50 contracts x 3 clause
types). This module embeds all of them with a local sentence-transformers
model (no extra API cost/quota) and lets you query in natural language, e.g.
"which contracts let either party terminate without cause" -- returning the
most relevant clauses ranked by cosine similarity.

Kept as a separate, optional module so the core pipeline (main.py) still
works even if someone skips this bonus step.
"""

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

_MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, runs on CPU


@dataclass
class ClauseRecord:
    contract_id: str
    clause_type: str
    text: str


class ClauseSearchIndex:
    def __init__(self, records: list[ClauseRecord]):
        self.records = [r for r in records if r.text and r.text.strip().lower() != "not found"]
        self.model = SentenceTransformer(_MODEL_NAME)
        self.embeddings = self.model.encode(
            [r.text for r in self.records], normalize_embeddings=True, show_progress_bar=False
        )

    def search(self, query: str, top_k: int = 5) -> list[tuple[ClauseRecord, float]]:
        query_vec = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = self.embeddings @ query_vec  # cosine similarity (vectors are normalized)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.records[i], float(scores[i])) for i in top_idx]


def build_index_from_output(output_rows: list[dict]) -> ClauseSearchIndex:
    """output_rows: list of dicts matching the pipeline's output CSV/JSON schema."""
    records = []
    for row in output_rows:
        for clause_type in ["termination_clause", "confidentiality_clause", "liability_clause"]:
            records.append(ClauseRecord(row["contract_id"], clause_type, row.get(clause_type, "")))
    return ClauseSearchIndex(records)


if __name__ == "__main__":
    # Quick manual smoke test with fake data
    demo_rows = [
        {"contract_id": "A", "termination_clause": "Either party may terminate with 30 days notice.",
         "confidentiality_clause": "Not found", "liability_clause": "Liability capped at fees paid."},
        {"contract_id": "B", "termination_clause": "This agreement terminates automatically after 5 years.",
         "confidentiality_clause": "Recipient shall keep information confidential.", "liability_clause": "Not found"},
    ]
    idx = build_index_from_output(demo_rows)
    for rec, score in idx.search("can this contract be cancelled early", top_k=3):
        print(f"{score:.3f} | {rec.contract_id} | {rec.clause_type} | {rec.text}")
