"""
data_loader.py
---------------
Thin compatibility wrapper around pdf_extractor.py so the rest of the
pipeline (main.py, scripts/compare_few_shot.py) has a stable, simple
interface: load_cuad_subset(num_contracts) -> list[Contract].

The actual PDF download + PyMuPDF extraction lives in pdf_extractor.py --
see that module for why we extract from raw PDFs rather than pre-extracted
text (the assignment explicitly requires PDF extraction).
"""

from dataclasses import dataclass, field

from src.pdf_extractor import load_cuad_subset_from_pdfs, write_manifest


@dataclass
class Contract:
    contract_id: str
    raw_text: str
    gold_labels: dict = field(default_factory=dict)
    extraction_status: str = "ok"


def load_cuad_subset(num_contracts: int = 50, write_manifest_file: bool = True) -> list[Contract]:
    extracted = load_cuad_subset_from_pdfs(num_contracts=num_contracts)
    if write_manifest_file:
        write_manifest(extracted)
    return [
        Contract(
            contract_id=c.contract_id,
            raw_text=c.raw_text,
            gold_labels=c.gold_labels,
            extraction_status=c.extraction_status,
        )
        for c in extracted
    ]


if __name__ == "__main__":
    sample = load_cuad_subset(num_contracts=3)
    for c in sample:
        print(c.contract_id, "-", c.extraction_status, "-", len(c.raw_text), "chars -- gold categories:", list(c.gold_labels.keys()))
