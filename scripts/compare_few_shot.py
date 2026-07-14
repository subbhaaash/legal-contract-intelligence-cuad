"""
compare_few_shot.py
---------------------
BONUS: quantifies whether the few-shot example in the system prompt actually
helps, instead of just asserting it does. Runs both prompt variants on a
small sample of contracts and reports, per variant:
  - found-rate (how often each clause type was marked "found")
  - grounded-rate (how often "found" clauses actually verify against the
    source text -- see llm_extractor._check_grounding)
  - gold F1 (only for contracts that have CUAD gold labels, see evaluate.py)

Usage:
    python scripts/compare_few_shot.py --sample_size 8

Writes evaluation/prompt_comparison.csv
"""

import argparse
import csv
import os

from dotenv import load_dotenv

from src.data_loader import load_cuad_subset
from src.evaluate import evaluate_contract
from src.llm_extractor import extract_clauses_and_summary
from src.preprocessor import normalize_text

load_dotenv()

CLAUSE_FIELDS = ["termination_clause", "confidentiality_clause", "liability_clause"]


def run_variant(contracts, few_shot: bool, model_name: str):
    found_counts = {f: 0 for f in CLAUSE_FIELDS}
    grounded_counts = {f: 0 for f in CLAUSE_FIELDS}
    f1_scores = {f: [] for f in CLAUSE_FIELDS}

    for contract in contracts:
        clean_text = normalize_text(contract.raw_text)
        extraction = extract_clauses_and_summary(clean_text, model_name=model_name, few_shot=few_shot)

        for field in CLAUSE_FIELDS:
            clause = extraction[field]
            if clause["found"]:
                found_counts[field] += 1
            if clause.get("grounded"):
                grounded_counts[field] += 1

        if contract.gold_labels:
            flat = {f: extraction[f]["text"] for f in CLAUSE_FIELDS}
            scores = evaluate_contract(flat, contract.gold_labels)
            for field, score in scores.items():
                if score is not None:
                    f1_scores[field].append(score)

    n = len(contracts)
    rows = []
    for field in CLAUSE_FIELDS:
        rows.append({
            "prompt_variant": "few-shot" if few_shot else "zero-shot",
            "clause_type": field,
            "found_rate": round(found_counts[field] / n, 2),
            "grounded_rate": round(grounded_counts[field] / n, 2),
            "avg_gold_f1": round(sum(f1_scores[field]) / len(f1_scores[field]), 3) if f1_scores[field] else None,
            "gold_samples": len(f1_scores[field]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_size", type=int, default=8)
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"))
    args = parser.parse_args()

    print(f"Loading {args.sample_size} contracts for comparison...")
    contracts = load_cuad_subset(num_contracts=args.sample_size)

    print("Running zero-shot pass...")
    zero_shot_rows = run_variant(contracts, few_shot=False, model_name=args.model)

    print("Running few-shot pass...")
    few_shot_rows = run_variant(contracts, few_shot=True, model_name=args.model)

    os.makedirs("evaluation", exist_ok=True)
    out_path = "evaluation/prompt_comparison.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(zero_shot_rows[0].keys()))
        writer.writeheader()
        writer.writerows(zero_shot_rows + few_shot_rows)

    print(f"Comparison saved to {out_path}")
    for row in zero_shot_rows + few_shot_rows:
        print(row)


if __name__ == "__main__":
    main()
