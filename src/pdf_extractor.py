"""
pdf_extractor.py
-----------------
Downloads the official CUAD v1 archive (raw PDFs + SQuAD-style gold labels)
and extracts contract text directly from the PDFs with PyMuPDF.

Why this exists: the assignment brief explicitly says "Extract the full
contract text from PDF files." An earlier version of this pipeline loaded
pre-extracted text from a HuggingFace mirror (theatticusproject/cuad-qa) for
convenience -- that's a real gap against the stated requirement, not just a
style choice, so this module replaces it as the primary ingestion path.
HuggingFace-style pre-extracted text is no longer used anywhere in the
pipeline; extraction happens locally from the PDFs.

Source: CUAD v1 official archive on Zenodo (10.5281/zenodo.4595826), which
Atticus Project's own documentation links to as the canonical download.
"""

import glob
import json
import logging
import os
import zipfile
from dataclasses import dataclass, field
from typing import Optional

import fitz  # PyMuPDF
import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CUAD_ZIP_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
CACHE_DIR = os.environ.get("CUAD_CACHE_DIR", ".cuad_cache")
ZIP_PATH = os.path.join(CACHE_DIR, "CUAD_v1.zip")
EXTRACT_DIR = os.path.join(CACHE_DIR, "CUAD_v1")


@dataclass
class ExtractedContract:
    contract_id: str          # PDF filename without extension -- used to join gold labels
    pdf_path: str
    raw_text: str
    page_count: int
    char_count: int
    extraction_status: str    # "ok" | "empty" | "error"
    error: Optional[str] = None
    gold_labels: dict = field(default_factory=dict)


def _ensure_dataset_downloaded():
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.isdir(EXTRACT_DIR) and glob.glob(os.path.join(EXTRACT_DIR, "**", "*.pdf"), recursive=True):
        logger.info("CUAD dataset already cached locally, skipping download.")
        return

    if not os.path.exists(ZIP_PATH):
        logger.info(f"Downloading CUAD v1 (~380MB) from {CUAD_ZIP_URL} ...")
        with requests.get(CUAD_ZIP_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(ZIP_PATH, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        logger.info("Download complete.")

    logger.info("Extracting archive...")
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(CACHE_DIR)


def _find_all_pdfs() -> list[str]:
    """
    Recursively locates every PDF in the extracted archive rather than
    hardcoding CUAD's internal folder layout (e.g. full_contract_pdf/Part_I/...).
    This is robust to minor archive-structure differences across CUAD mirrors
    and avoids OS-dependent directory listing order.
    """
    pdfs = glob.glob(os.path.join(EXTRACT_DIR, "**", "*.pdf"), recursive=True)
    return sorted(pdfs)  # deterministic ordering -- NOT os.listdir() order


def _find_gold_labels_json() -> Optional[str]:
    matches = glob.glob(os.path.join(EXTRACT_DIR, "**", "CUAD_v1.json"), recursive=True)
    return matches[0] if matches else None


def _load_gold_labels(json_path: str) -> dict:
    """
    Parses CUAD's SQuAD 2.0-style JSON into {contract_title: {category: [gold spans]}}.
    Only categories relevant to Termination and Liability are kept -- CUAD has
    no standalone "Confidentiality" category in its official 41-category list
    (verified against the Atticus Project's published category table), so we
    do not fabricate a confidentiality gold mapping. See evaluate.py / README
    for how this is handled.
    """
    RELEVANT_CATEGORIES = {
        "termination_clause": ["Termination for Convenience", "Notice to Terminate Renewal", "Post-Termination Services"],
        "liability_clause": ["Cap on Liability", "Uncapped Liability", "Liquidated Damages"],
    }

    with open(json_path) as f:
        squad_data = json.load(f)

    gold_by_title = {}
    for entry in squad_data["data"]:
        title = entry["title"]
        gold_by_title.setdefault(title, {})
        for paragraph in entry["paragraphs"]:
            for qa in paragraph["qas"]:
                for target_field, categories in RELEVANT_CATEGORIES.items():
                    if any(cat.lower() in qa["question"].lower() for cat in categories):
                        texts = [a["text"] for a in qa.get("answers", []) if a.get("text")]
                        if texts:
                            gold_by_title[title].setdefault(target_field, [])
                            gold_by_title[title][target_field].extend(texts)
    return gold_by_title


def _extract_pdf_text(pdf_path: str) -> tuple[str, int, str, Optional[str]]:
    """Returns (text, page_count, status, error)."""
    try:
        doc = fitz.open(pdf_path)
        pages_text = [page.get_text("text") for page in doc]
        page_count = len(pages_text)
        text = "\n\n".join(pages_text)
        if not text.strip():
            return "", page_count, "empty", None
        return text, page_count, "ok", None
    except Exception as e:
        return "", 0, "error", str(e)


def load_cuad_subset_from_pdfs(num_contracts: int = 50) -> list[ExtractedContract]:
    """
    Downloads (if needed) and extracts a deterministic subset of CUAD
    contracts directly from the original PDFs.
    """
    _ensure_dataset_downloaded()

    all_pdfs = _find_all_pdfs()
    if not all_pdfs:
        raise RuntimeError(
            f"No PDFs found under {EXTRACT_DIR} after extraction -- archive layout may have changed."
        )
    subset_paths = all_pdfs[:num_contracts]  # deterministic: sorted path order, not filesystem order

    gold_json_path = _find_gold_labels_json()
    gold_by_title = _load_gold_labels(gold_json_path) if gold_json_path else {}
    if not gold_json_path:
        logger.warning("CUAD_v1.json not found in archive -- gold-label evaluation will be skipped.")

    results = []
    for pdf_path in subset_paths:
        contract_id = os.path.splitext(os.path.basename(pdf_path))[0]
        text, page_count, status, error = _extract_pdf_text(pdf_path)
        results.append(ExtractedContract(
            contract_id=contract_id,
            pdf_path=pdf_path,
            raw_text=text,
            page_count=page_count,
            char_count=len(text),
            extraction_status=status,
            error=error,
            gold_labels=gold_by_title.get(contract_id, {}),
        ))

    ok_count = sum(1 for r in results if r.extraction_status == "ok")
    logger.info(f"Extracted {ok_count}/{len(results)} contracts successfully from PDFs.")
    return results


def write_manifest(contracts: list[ExtractedContract], out_path: str = "data/subset_manifest.csv"):
    """Reproducibility artifact: exact list of which 50 contracts were used and how extraction went."""
    import csv
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["contract_id", "pdf_path", "page_count", "char_count", "extraction_status", "error"])
        writer.writeheader()
        for c in contracts:
            writer.writerow({
                "contract_id": c.contract_id, "pdf_path": c.pdf_path, "page_count": c.page_count,
                "char_count": c.char_count, "extraction_status": c.extraction_status, "error": c.error,
            })
    logger.info(f"Manifest written to {out_path}")


if __name__ == "__main__":
    sample = load_cuad_subset_from_pdfs(num_contracts=3)
    for c in sample:
        print(c.contract_id, "-", c.extraction_status, "-", c.page_count, "pages -", c.char_count, "chars")
