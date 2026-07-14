"""
evaluate.py
------------
OPTIONAL accuracy sanity-check: compares the LLM's extracted clauses against
CUAD's human-annotated gold spans (see data_loader.GOLD_LABEL_KEYWORDS) using
token-overlap F1 -- the same style of metric used in the original CUAD paper
for span extraction, simplified for our purposes.

This is NOT a substitute for the assignment's actual deliverable (the LLM
extraction is the deliverable). It exists purely to give an honest, numeric
answer to "how good is my extraction?" instead of eyeballing 50 rows, which
directly speaks to the "Accuracy" grading criterion.
"""

import re


def _tokenize(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def token_f1(prediction: str, gold: str) -> float:
    if not gold or gold.strip().lower() == "not found":
        return None  # nothing to compare against
    pred_tokens, gold_tokens = _tokenize(prediction), _tokenize(gold)
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = len(pred_tokens & gold_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_contract(prediction: dict, gold_labels: dict) -> dict:
    """
    prediction: {"termination_clause": "...", "confidentiality_clause": "...", "liability_clause": "..."}
    gold_labels: {"termination_clause": ["span1", "span2", ...], ...}  (from data_loader.Contract.gold_labels)
    Returns per-clause F1 (or None if CUAD had no gold span for that category on this contract).
    """
    scores = {}
    for clause_type in ["termination_clause", "confidentiality_clause", "liability_clause"]:
        gold_spans = gold_labels.get(clause_type, [])
        if not gold_spans:
            scores[clause_type] = None
            continue
        # Best-case F1 against any of the (possibly multiple) gold spans for this category
        best = max((token_f1(prediction.get(clause_type, ""), g) or 0.0) for g in gold_spans)
        scores[clause_type] = round(best, 3)
    return scores


def summarize_eval(all_scores: list[dict]) -> dict:
    """Averages per-clause F1 across contracts, ignoring None (no gold available)."""
    summary = {}
    for clause_type in ["termination_clause", "confidentiality_clause", "liability_clause"]:
        vals = [s[clause_type] for s in all_scores if s.get(clause_type) is not None]
        summary[clause_type] = round(sum(vals) / len(vals), 3) if vals else None
        summary[f"{clause_type}_coverage"] = f"{len(vals)}/{len(all_scores)} contracts had gold labels"
    return summary
