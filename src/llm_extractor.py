"""
llm_extractor.py
----------------
Extracts Termination, Confidentiality, and Liability clauses from a contract
and generates a 100-150 word summary using the official Google Gen AI SDK.

Main responsibilities:
1. Load the Gemini API key securely from environment variables.
2. Request structured JSON output from Gemini.
3. Validate the response with Pydantic.
4. Retry temporary API failures with exponential backoff.
5. Check whether extracted clauses are grounded in the source contract.
6. Process unusually long contracts through a map-reduce workflow.
7. Enforce the assignment's 100-150 word summary requirement.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    stop_after_attempt,
    wait_exponential,
)

from src.preprocessor import chunk_text


logger = logging.getLogger(__name__)


CLAUSE_FIELDS = (
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
)

MIN_SUMMARY_WORDS = 100
MAX_SUMMARY_WORDS = 150
MAX_MERGED_CLAUSES_PER_TYPE = 3
SchemaType = TypeVar("SchemaType", bound=BaseModel)


def _parse_structured_response(
    response: Any,
    schema: type[SchemaType],
    response_name: str,
) -> SchemaType:
    """
    Parse a structured Gemini response safely.

    The official Google Gen AI SDK may return an already parsed Pydantic
    object through response.parsed. When that object is unavailable or
    unusable, this function falls back to validating response.text as JSON.

    Parameters
    ----------
    response:
        Raw response returned by the Gemini SDK.

    schema:
        Pydantic model expected for the response.

    response_name:
        Human-readable name used in validation error messages.

    Returns
    -------
    SchemaType:
        A validated Pydantic model instance.
    """

    parsed = getattr(response, "parsed", None)

    if isinstance(parsed, schema):
        return parsed

    if parsed is not None:
        try:
            return schema.model_validate(parsed)

        except ValidationError:
            logger.warning(
                "Gemini returned an unusable parsed %s response. "
                "Falling back to response.text.",
                response_name,
            )

    raw_text = (
        getattr(response, "text", None)
        or ""
    ).strip()

    if not raw_text:
        raise ValueError(
            f"Gemini returned an empty {response_name} response."
        )

    try:
        return schema.model_validate_json(raw_text)

    except ValidationError as error:
        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None

        finish_reason = (
            getattr(candidate, "finish_reason", None)
            if candidate is not None
            else None
        )

        finish_message = (
            getattr(candidate, "finish_message", None)
            if candidate is not None
            else None
        )

        usage_metadata = getattr(
            response,
            "usage_metadata",
            None,
        )

        raise ValueError(
            "Gemini structured response was invalid. "
            f"response_name={response_name}; "
            f"finish_reason={finish_reason}; "
            f"finish_message={finish_message}; "
            f"output_characters={len(raw_text)}; "
            f"usage_metadata={usage_metadata}; "
            f"validation_error={error}"
        ) from error
# ---------------------------------------------------------------------------
# Structured response models
# ---------------------------------------------------------------------------

class ClauseResult(BaseModel):
    """
    Represents one extracted clause category.

    text:
        Verbatim or near-verbatim text from the contract.

    found:
        True only when the requested clause is explicitly present.

    confidence:
        Model-reported confidence between 0 and 1. This is an auxiliary
        review signal, not a calibrated probability.
    """

    text: str = Field(
        description=(
            "Exact verbatim contract text copied from the supplied source. "
            "Do not paraphrase, shorten, summarize, correct wording, or use "
            "ellipses. Include complete directly connected subclauses. "
            "When multiple separate provisions are relevant, separate the "
            "complete source excerpts with two newline characters. Use "
            "'Not found' only when the clause is absent."
        )
    )

    found: bool = Field(
        description=(
            "True only when the requested clause is explicitly present "
            "in the supplied contract text."
        )
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence from 0.0 to 1.0.",
    )


class ContractExtraction(BaseModel):
    """Complete structured result returned for one contract or chunk."""

    termination_clause: ClauseResult
    confidentiality_clause: ClauseResult
    liability_clause: ClauseResult

    summary: str = Field(
        description=(
            "A neutral 100-150 word summary covering the agreement purpose, "
            "the key obligations of each party, and notable risks or penalties."
        )
    )


class SummaryResult(BaseModel):
    """Structured response used when generating or repairing a summary."""

    summary: str


# ---------------------------------------------------------------------------
# Prompt instructions
# ---------------------------------------------------------------------------

BASE_SYSTEM_INSTRUCTION = """
You are a careful legal-contract extraction assistant.

Your tasks are:

1. Extract provisions that expressly create a termination right, termination
   trigger, termination notice requirement, cure period, insolvency trigger,
   or other condition that directly causes or permits termination.

2. Extract confidentiality duties, restrictions, permitted disclosures,
   exceptions, survival periods, and directly necessary definitions.

3. Extract provisions that directly govern legal liability, including
   liability caps, exclusions of damages, waivers, indemnification
   obligations, limitations of remedies, or explicit allocation of loss.

4. Write a neutral contract summary.

CLAUSE CATEGORY BOUNDARIES:

Termination:
- Include only language that expressly permits, requires, triggers, or causes
  termination, or directly states the notice or cure conditions for
  termination.
- Do not include a general contract term, renewal procedure, ordinary
  expiration language, or duration provision merely because it appears near
  a termination article.
- A term or renewal provision may be included only when it independently
  states a termination, non-renewal, or expiry consequence responsive to the
  requested category.
- Include directly connected numbered or lettered subclauses when they form
  part of the selected termination provision.

Confidentiality:
- Include confidentiality obligations, restrictions on use or disclosure,
  permitted-disclosure exceptions, survival duration, and directly relevant
  definitions.
- Do not include unrelated operational, commercial, or technical provisions
  merely because they mention confidential information once.
- Include a definition only when it is directly necessary to understand the
  extracted confidentiality duties.

Liability:
- Include only provisions that directly allocate, impose, waive, cap, limit,
  exclude, or indemnify legal liability, damages, remedies, or loss.
- The mere appearance of words such as "liability", "liable", or "without
  liability" does not make a provision a liability clause.
- Do not include an operational permission, service suspension right,
  content-removal right, performance obligation, or business remedy merely
  because it states that an action may be taken "without liability".
- Prefer the agreement's dedicated limitation-of-liability, damages,
  indemnification, waiver, or remedies provisions.

CLAUSE EXTRACTION RULES:

- Use only information explicitly present in the supplied contract text.
- Copy selected contractual language exactly from the supplied source.
- Never paraphrase, summarize, rewrite, shorten, correct, or complete legal
  language.
- Never insert ellipses.
- If a requested clause is absent, return:
  {"text": "Not found", "found": false, "confidence": <0.0 to 1.0>}
- Select only provisions directly responsive to the requested category.
- Once a provision is selected, include its complete relevant sentences and
  directly connected numbered or lettered subclauses.
- Do not include neighboring sections merely because they appear under the
  same article heading.
- When multiple separate provisions are directly relevant, return each
  complete excerpt separated by exactly two newline characters.
- Confidence is only a manual-review signal.

SUMMARY RULES:

- The summary must contain between 100 and 150 words.
- State the purpose of the agreement.
- Describe the key obligations of each party.
- Identify notable risks, penalties, termination exposure,
  confidentiality duties, or liability limits when present.
- Use neutral and factual language.
- Do not provide legal advice.
- Do not invent facts.
""".strip()


FEW_SHOT_EXAMPLE = """
EXAMPLE CONTRACT EXCERPT:

"The initial term of this Agreement is five years and may be renewed by
mutual agreement.

Either party may terminate this Agreement upon thirty days' written notice.

The Recipient shall keep Confidential Information secret during and after
the term.

Neither party's aggregate liability shall exceed the fees paid during the
preceding twelve months.

The Provider may suspend prohibited content without liability until the
content is removed."

CORRECT INTERPRETATION:

- Do not classify the five-year term and renewal sentence as a termination
  clause because it does not itself create a termination right or trigger.
- Extract the exact thirty-day written-notice sentence as termination.
- Extract the exact secrecy obligation as confidentiality.
- Extract the exact aggregate-liability cap as liability.
- Do not classify the operational content-suspension sentence as a general
  liability clause merely because it contains the words "without liability".
- The summary must remain factual and contain 100-150 words.
""".strip()

STRICT_VERBATIM_RULES = """
STRICT VERBATIM EXTRACTION OVERRIDE:

1. For every clause marked found=true, copy the relevant contractual
   provision exactly from the supplied source text.

2. Do not paraphrase, summarize, rewrite, shorten, modernize, or correct
   the contractual wording.

3. Never insert ellipses such as "..." or "…".

4. Once a provision is selected, include its complete relevant sentences
   and all directly connected numbered or lettered subclauses. Do not stop
   midway through a subsection.

5. When multiple separate provisions are relevant to the same category,
   return each complete source excerpt separated by exactly two newline
   characters.

6. Ignore obvious PDF page headers and footers; they are not contractual
   language.

7. These strict rules override any earlier wording that permits
   near-verbatim text, light trimming, excerpts, or shortened quotations.
"""


def _get_system_instruction(few_shot: bool) -> str:
    """
    Return the extraction instruction with strict verbatim requirements.
    """

    base_instruction = (
        f"{BASE_SYSTEM_INSTRUCTION}\n\n"
        f"{STRICT_VERBATIM_RULES}"
    )

    if few_shot:
        return (
            f"{base_instruction}\n\n"
            f"{FEW_SHOT_EXAMPLE}"
        )

    return base_instruction


# ---------------------------------------------------------------------------
# Gemini client
# ---------------------------------------------------------------------------

def _create_client() -> genai.Client:
    """
    Create the official Google Gen AI client.

    The repository accepts either:
    - GOOGLE_API_KEY
    - GEMINI_API_KEY

    The real key must remain inside the local .env file and must never
    be committed to GitHub.
    """

    api_key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )

    if not api_key:
        raise EnvironmentError(
            "Gemini API key is missing. Add GOOGLE_API_KEY or "
            "GEMINI_API_KEY to the local .env file."
        )

    return genai.Client(api_key=api_key)


# ---------------------------------------------------------------------------
# Gemini API calls
# ---------------------------------------------------------------------------

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(
        multiplier=2,
        min=2,
        max=30,
    ),
    before_sleep=before_sleep_log(
        logger,
        logging.WARNING,
    ),
    reraise=True,
)
def _call_extraction(
    client: genai.Client,
    model_name: str,
    contract_text: str,
    system_instruction: str,
) -> ContractExtraction:
    """
    Send one clause-extraction request to Gemini.

    Both the API request and response validation are inside the retry
    boundary. Temporary API failures or malformed responses can therefore
    be retried up to four times.
    """

    prompt = (
        "Analyze the contract text below. Extract the three requested "
        "clause categories and write the required summary.\n\n"
        f"CONTRACT TEXT:\n{contract_text}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.LOW,
            ),
            response_mime_type="application/json",
            response_schema=ContractExtraction,
        ),
    )

    return _parse_structured_response(
    response=response,
    schema=ContractExtraction,
    response_name="extraction",
)


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(
        multiplier=2,
        min=2,
        max=30,
    ),
    before_sleep=before_sleep_log(
        logger,
        logging.WARNING,
    ),
    reraise=True,
)
def _call_summary(
    client: genai.Client,
    model_name: str,
    source_material: str,
) -> str:
    """
    Generate a summary-only response.

    This function is used:
    - when a summary falls outside the 100-150 word requirement;
    - when multiple chunk-level results must be combined.
    """

    instruction = (
        "Write one neutral contract summary containing 100 to 150 words. "
        "Cover the agreement purpose, the key obligations of each party, "
        "and notable risks or penalties. Use only the supplied material. "
        "Do not invent facts and do not provide legal advice."
    )

    response = client.models.generate_content(
        model=model_name,
        contents=(
            f"{instruction}\n\n"
            f"SOURCE MATERIAL:\n{source_material}"
        ),
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL,
            ),
            response_mime_type="application/json",
            response_schema=SummaryResult,
        ),
    )

    result = _parse_structured_response(
        response=response,
        schema=SummaryResult,
        response_name="summary",
    )

    return result.summary.strip()


# ---------------------------------------------------------------------------
# Summary validation
# ---------------------------------------------------------------------------

def _word_count(text: str) -> int:
    """Count words in a summary."""

    return len(
        re.findall(
            r"\b[\w'-]+\b",
            text,
        )
    )


def _ensure_summary_length(
    summary: str,
    client: genai.Client,
    model_name: str,
    source_material: str,
) -> str:
    """
    Enforce the assignment's 100-150 word summary requirement.

    A valid summary is returned unchanged. An invalid summary is regenerated
    once through the dedicated summary call.
    """

    count = _word_count(summary)

    if MIN_SUMMARY_WORDS <= count <= MAX_SUMMARY_WORDS:
        return summary.strip()

    logger.warning(
        "Summary contained %s words. Regenerating it to meet "
        "the 100-150 word requirement.",
        count,
    )

    repaired_summary = _call_summary(
        client=client,
        model_name=model_name,
        source_material=(
            "PREVIOUS SUMMARY THAT MUST BE CORRECTED:\n"
            f"{summary}\n\n"
            "RELEVANT SOURCE MATERIAL:\n"
            f"{source_material}"
        ),
    )

    repaired_count = _word_count(
        repaired_summary
    )

    if not MIN_SUMMARY_WORDS <= repaired_count <= MAX_SUMMARY_WORDS:
        raise ValueError(
            "Summary validation failed after repair. "
            f"Expected 100-150 words but received {repaired_count}."
        )

    return repaired_summary


# ---------------------------------------------------------------------------
# Clause grounding validation
# ---------------------------------------------------------------------------

def _normalize_for_grounding(text: str) -> str:
    """
    Normalize text for grounding comparisons.

    Case and punctuation differences are removed while word order is
    preserved.
    """

    return " ".join(
        re.findall(
            r"[a-z0-9]+",
            text.lower(),
        )
    )

def _check_grounding(
    clause_text: str,
    source_text: str,
) -> bool | None:
    """
    Fail-closed grounding check.

    Every returned excerpt must appear verbatim, after normalization,
    inside the supplied source text. Ellipsized output is rejected.
    """

    if (
        not clause_text
        or clause_text.strip().lower() == "not found"
    ):
        return None

    # Ellipses indicate that source language was omitted.
    if re.search(r"(?:\.{3,}|…)", clause_text):
        return False

    normalized_source = _normalize_for_grounding(
        source_text
    )

    excerpts = [
        excerpt.strip()
        for excerpt in re.split(
            r"\n\s*\n+",
            clause_text,
        )
        if excerpt.strip()
    ]

    if not excerpts:
        return False

    for excerpt in excerpts:
        normalized_excerpt = _normalize_for_grounding(
            excerpt
        )

        if (
            not normalized_excerpt
            or normalized_excerpt not in normalized_source
        ):
            return False

    return True

def _normalize_clause_result(
    clause: ClauseResult,
    source_text: str,
) -> dict[str, Any]:
    """
    Make the clause fields internally consistent and attach grounding status.
    """

    text = clause.text.strip()
    found = bool(clause.found)

    if (
        not found
        or not text
        or text.lower() == "not found"
    ):
        return {
            "text": "Not found",
            "found": False,
            "confidence": float(clause.confidence),
            "grounded": None,
        }

    return {
        "text": text,
        "found": True,
        "confidence": float(clause.confidence),
        "grounded": _check_grounding(
            text,
            source_text,
        ),
    }
_DANGLING_CLAUSE_END_PATTERN = re.compile(
    r"(?:"
    r"\b(?:may|shall|must|will|can|could|would|should|might)"
    r"|"
    r"\b(?:and|or|nor|but|if|unless|than|as|of|to|for|from|"
    r"with|without|by|under|within|upon|through|between|among|"
    r"against)"
    r"|"
    r"\b(?:the|a|an|this|that|these|those|any|each|either|"
    r"neither|such)"
    r"|"
    r"\b(?:pursuant\s+to|subject\s+to|"
    r"in\s+accordance\s+with|with\s+respect\s+to|"
    r"in\s+respect\s+of|arising\s+under|"
    r"arising\s+out\s+of|based\s+on)"
    r")\s*$",
    flags=re.IGNORECASE,
)


def _should_join_candidate_blocks(
    previous: str,
    current: str,
) -> bool:
    """
    Detect a blank-line break that occurred inside one sentence.

    This commonly happens at PDF page or layout boundaries. Completed
    sentences, headings, colon-introduced lists, and genuine paragraph
    boundaries remain separate.
    """

    previous_compact = re.sub(
        r"\s+",
        " ",
        previous,
    ).strip()

    current_compact = re.sub(
        r"\s+",
        " ",
        current,
    ).strip()

    if not previous_compact or not current_compact:
        return False

    if re.search(
        r'[.!?:;]["”’\)\]]*$',
        previous_compact,
    ):
        return False

    if _DANGLING_CLAUSE_END_PATTERN.search(
        previous_compact
    ):
        return True

    begins_with_list_marker = bool(
        re.match(
            r"^(?:[•▪◦‣*+\-]|"
            r"\([a-z0-9ivxlc]+\)|"
            r"[a-z0-9ivxlc]+[.)])\s*",
            current_compact,
            flags=re.IGNORECASE,
        )
    )

    return (
        not begins_with_list_marker
        and current_compact[0].islower()
    )


def _is_dangling_candidate_excerpt(
    text: str,
) -> bool:
    """
    Return True when an excerpt ends with an obvious unfinished phrase.
    """

    compact = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    if not compact:
        return True

    return bool(
        _DANGLING_CLAUSE_END_PATTERN.search(
            compact
        )
    )


def _split_candidate_excerpts(
    text: str,
) -> list[str]:
    """
    Split model-returned text into independently reviewable provisions.

    Mid-sentence PDF/page breaks are healed before semantic adjudication.
    Section subclauses and colon-introduced bullet lists remain attached
    to their introducing provision.
    """

    raw_blocks = [
        block.strip()
        for block in re.split(
            r"\n\s*\n+",
            text,
        )
        if block.strip()
    ]

    if not raw_blocks:
        return []

    blocks: list[str] = []

    for block in raw_blocks:
        if (
            blocks
            and _should_join_candidate_blocks(
                blocks[-1],
                block,
            )
        ):
            blocks[-1] = (
                f"{blocks[-1]}\n\n{block}"
            )
        else:
            blocks.append(block)

    section_heading_pattern = re.compile(
        r"^(?:section|article)\s+"
        r"[a-z0-9ivxlc().\-]+",
        flags=re.IGNORECASE,
    )

    list_item_pattern = re.compile(
        r"^\s*(?:"
        r"[•▪◦‣*+\-]\s*"
        r"|\([a-z0-9ivxlc]+\)\s+"
        r"|[a-z0-9ivxlc]+[.)]\s+"
        r")",
        flags=re.IGNORECASE,
    )

    excerpts: list[str] = []
    current: list[str] = []

    current_has_heading = False
    current_heading_is_short = False
    current_accepts_list = False

    def flush_current() -> None:
        nonlocal current
        nonlocal current_has_heading
        nonlocal current_heading_is_short
        nonlocal current_accepts_list

        if current:
            excerpts.append(
                "\n\n".join(current)
            )

        current = []
        current_has_heading = False
        current_heading_is_short = False
        current_accepts_list = False

    for block in blocks:
        is_section_heading = bool(
            section_heading_pattern.match(
                block
            )
        )

        is_list_item = bool(
            list_item_pattern.match(
                block
            )
        )

        if is_section_heading:
            flush_current()

            current = [block]
            current_has_heading = True
            current_heading_is_short = (
                len(block.split()) <= 12
            )
            current_accepts_list = (
                block.rstrip().endswith(":")
            )
            continue

        if (
            current
            and current_has_heading
            and (
                is_list_item
                or current_heading_is_short
            )
        ):
            current.append(block)
            current_heading_is_short = False
            current_accepts_list = (
                is_list_item
                or block.rstrip().endswith(":")
            )
            continue

        if (
            current
            and current_accepts_list
            and is_list_item
        ):
            current.append(block)
            current_accepts_list = True
            continue

        flush_current()

        if block.rstrip().endswith(":"):
            current = [block]
            current_accepts_list = True
        else:
            excerpts.append(block)

    flush_current()

    return excerpts


def _matches_any_pattern(
    text: str,
    patterns: tuple[str, ...],
) -> bool:
    """Return True when text matches at least one supplied regex pattern."""

    return any(
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        is not None
        for pattern in patterns
    )


def _is_relevant_termination_excerpt(
    excerpt: str,
) -> bool:
    """
    Keep agreement-level termination rights and triggers.

    General duration language, post-termination consequences, and termination
    of only a subordinate licence or service are excluded.
    """

    direct_termination_patterns = (
        r"\b(?:may|shall|can|is entitled to|has the right to)"
        r"\s+(?:immediately\s+)?terminate\b",
        r"\b(?:this|the)\s+agreement\s+"
        r"(?:shall|will|may)\s+"
        r"(?:automatically\s+)?terminate\b",
        r"\btermination\s+by\b",
        r"\bnotice\s+of\s+termination\b",
        r"\bright\s+to\s+terminate\b",
        r"\bnon[- ]renewal\b",
        r"\b(?:this|the)\s+agreement\s+"
        r"(?:shall|will)\s+"
        r"(?:automatically\s+)?expire\b",
    )

    has_direct_termination = _matches_any_pattern(
        excerpt,
        direct_termination_patterns,
    )

    subordinate_object = _matches_any_pattern(
        excerpt,
        (
            r"\bterminate(?:\s+or\s+suspend)?\s+"
            r"(?:the\s+)?(?:trademark\s+)?"
            r"(?:license|licence|license grant|service|order)\b",
        ),
    )

    agreement_scope = _matches_any_pattern(
        excerpt,
        (
            r"\bterminate\s+(?:this|the)\s+agreement\b",
            r"\b(?:this|the)\s+agreement\s+"
            r"(?:shall|will|may)\s+"
            r"(?:automatically\s+)?terminate\b",
            r"\btermination\s+by\b",
        ),
    )

    if subordinate_object and not agreement_scope:
        return False

    starts_as_post_termination_effect = (
        re.match(
            r"^(?:upon|following|after)\s+"
            r"(?:the\s+)?(?:expiration|termination)\b",
            excerpt.strip(),
            flags=re.IGNORECASE,
        )
        is not None
    )

    if (
        starts_as_post_termination_effect
        and not has_direct_termination
    ):
        return False

    return has_direct_termination


def _is_relevant_confidentiality_excerpt(
    excerpt: str,
) -> bool:
    """
    Keep confidentiality definitions, duties, restrictions, and exceptions.

    Remedy-only language is excluded unless the excerpt also states an actual
    confidentiality obligation or restriction.
    """

    confidentiality_duty_patterns = (
        r"\bconfidential treatment\b",
        r"\bstrict confidence\b",
        r"\b(?:remain|be kept|be held)\s+"
        r"(?:strictly\s+)?confidential"
        r"(?:\s+and\s+secret)?\b",
        r"\bkeep\b.{0,120}\bconfidential\b",
        r"\bhold\b.{0,120}\bconfidential\b",
        r"\b(?:shall|will|must|may)\s+not\b"
        r".{0,180}\b(?:disclose|use|utili[sz]\w*|"
        r"duplicate|copy|reveal)\b",
        r"\bmake\s+no\s+use\s+of\b"
        r".{0,100}\bconfidential information\b",
        r"\bprotect(?:\s+and\s+treat)?\b"
        r".{0,180}\bconfidential information\b",
        r"\bconfidential information\b"
        r".{0,160}\b(?:same degree of care|"
        r"reasonable care)\b",
        r"\bprevent the disclosure\b",
        r"\bconfidential information\b\s+"
        r"(?:means|does not include)\b",
        r"\bdeemed\b.{0,100}"
        r"\bconfidential information\b",
        r"\bconfidentiality restrictions?\b",
        r"\bpermitted disclosures?\b",
        r"\bnon[- ]disclosure\b",
        r"\baccess to\b.{0,100}"
        r"\bconfidential information\b",
    )

    remedy_patterns = (
        r"\binjunctive relief\b",
        r"\bequitable relief\b",
        r"\bspecific performance\b",
        r"\bremedies at law\b",
    )

    has_confidentiality_duty = _matches_any_pattern(
        excerpt,
        confidentiality_duty_patterns,
    )

    is_remedy_only = (
        _matches_any_pattern(
            excerpt,
            remedy_patterns,
        )
        and not has_confidentiality_duty
    )

    if is_remedy_only:
        return False

    return has_confidentiality_duty


def _is_relevant_liability_excerpt(
    excerpt: str,
) -> bool:
    """
    Keep direct liability, damages, indemnity, waiver, and remedy limitations.

    Operational permissions that merely contain incidental wording such as
    "without liability" are excluded.
    """

    strong_liability_patterns = (
        r"\blimitation(?:s)? of liability\b",
        r"\baggregate\b.{0,100}\bliability\b",
        r"\bin no event\b.{0,160}\bliable\b",
        r"\bliability\b.{0,100}"
        r"\b(?:not exceed|be limited|be capped)\b",
        r"\b(?:indirect|incidental|consequential|special|"
        r"punitive|exemplary)\b.{0,160}\bdamages\b",
        r"\bindemnif(?:y|ies|ied|ication)\b",
        r"\bhold harmless\b",
        r"\bsole and exclusive remedy\b",
        r"\bexclusive remedy\b",
        r"\blimitation of remedies\b",
        r"\bliquidated damages\b",
        r"\bwaiv(?:e|es|ed|er)\b.{0,100}"
        r"\b(?:liability|damages|claims?)\b",
        r"\brelease(?:d)?\b.{0,100}"
        r"\bfrom liability\b",
    )

    incidental_no_liability_patterns = (
        r"\bwithout liability\b",
        r"\bno liability\b",
        r"\bshall have no liability\b",
    )

    operational_patterns = (
        r"\bsuspend\b",
        r"\bdiscontinue\b",
        r"\bremove\b",
        r"\bprevent\b",
        r"\bopt out\b",
        r"\bcontent\b",
        r"\badvertising\b",
        r"\bservice\b",
    )

    has_strong_liability_signal = _matches_any_pattern(
        excerpt,
        strong_liability_patterns,
    )

    has_incidental_no_liability = _matches_any_pattern(
        excerpt,
        incidental_no_liability_patterns,
    )

    has_operational_context = _matches_any_pattern(
        excerpt,
        operational_patterns,
    )

    if has_strong_liability_signal:
        return True

    if (
        has_incidental_no_liability
        and has_operational_context
    ):
        return False

    return has_incidental_no_liability


def _is_semantically_relevant_excerpt(
    field: str,
    excerpt: str,
) -> bool:
    """Apply the conservative category rule for one extracted excerpt."""

    if field == "termination_clause":
        return _is_relevant_termination_excerpt(
            excerpt
        )

    if field == "confidentiality_clause":
        return _is_relevant_confidentiality_excerpt(
            excerpt
        )

    if field == "liability_clause":
        return _is_relevant_liability_excerpt(
            excerpt
        )

    return False


def _adjudicate_clause_result(
    field: str,
    clause_result: dict[str, Any],
    source_text: str,
) -> dict[str, Any]:
    """
    Remove irrelevant or structurally incomplete excerpts.

    Every retained excerpt must remain semantically relevant, complete,
    and strictly grounded in the supplied source text.
    """

    if not clause_result.get("found"):
        return clause_result

    original_text = str(
        clause_result.get(
            "text",
            "",
        )
    ).strip()

    excerpts = _split_candidate_excerpts(
        original_text
    )

    semantically_relevant = [
        excerpt
        for excerpt in excerpts
        if _is_semantically_relevant_excerpt(
            field,
            excerpt,
        )
    ]

    semantic_removed_count = (
        len(excerpts)
        - len(semantically_relevant)
    )

    retained_excerpts = [
        excerpt
        for excerpt in semantically_relevant
        if not _is_dangling_candidate_excerpt(
            excerpt
        )
    ]

    incomplete_removed_count = (
        len(semantically_relevant)
        - len(retained_excerpts)
    )

    if semantic_removed_count:
        logger.info(
            "Semantic adjudicator removed %s/%s "
            "irrelevant excerpt(s) from %s.",
            semantic_removed_count,
            len(excerpts),
            field,
        )

    if incomplete_removed_count:
        logger.warning(
            "Completeness guard removed %s "
            "dangling excerpt(s) from %s.",
            incomplete_removed_count,
            field,
        )

    if not retained_excerpts:
        return {
            "text": "Not found",
            "found": False,
            "confidence": float(
                clause_result.get(
                    "confidence",
                    0.5,
                )
            ),
            "grounded": None,
        }

    filtered_text = "\n\n".join(
        retained_excerpts
    )

    grounded = _check_grounding(
        filtered_text,
        source_text,
    )

    if grounded is not True:
        logger.warning(
            "Semantic adjudication produced an "
            "ungrounded %s result. Failing closed.",
            field,
        )

        return {
            "text": "Not found",
            "found": False,
            "confidence": float(
                clause_result.get(
                    "confidence",
                    0.5,
                )
            ),
            "grounded": None,
        }

    return {
        "text": filtered_text,
        "found": True,
        "confidence": float(
            clause_result.get(
                "confidence",
                0.5,
            )
        ),
        "grounded": True,
    }

def _postprocess(
    extraction: ContractExtraction,
    source_text: str,
) -> dict[str, Any]:
    """
    Normalize, semantically adjudicate, and ground the model response.
    """

    result: dict[str, Any] = {
        "summary": extraction.summary.strip()
    }

    for field in CLAUSE_FIELDS:
        normalized_result = (
            _normalize_clause_result(
                getattr(
                    extraction,
                    field,
                ),
                source_text,
            )
        )

        result[field] = (
            _adjudicate_clause_result(
                field=field,
                clause_result=normalized_result,
                source_text=source_text,
            )
        )

    return result


# ---------------------------------------------------------------------------
# Long-document merging
# ---------------------------------------------------------------------------

def _deduplicate_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Remove duplicate clause candidates.

    When duplicate text appears more than once, the candidate with the higher
    confidence value is retained.
    """

    best_by_text: dict[
        str,
        dict[str, Any],
    ] = {}

    for candidate in candidates:
        normalized_text = _normalize_for_grounding(
            candidate.get("text", "")
        )

        if not normalized_text:
            continue

        existing = best_by_text.get(
            normalized_text
        )

        if (
            existing is None
            or candidate.get("confidence", 0.0)
            > existing.get("confidence", 0.0)
        ):
            best_by_text[normalized_text] = candidate

    return list(
        best_by_text.values()
    )


def _merge_clause_candidates(
    partials: list[dict[str, Any]],
    field: str,
    source_text: str,
) -> dict[str, Any]:
    """
    Merge one clause category across multiple contract chunks.

    Grounded candidates are preferred. Higher-confidence candidates are then
    ranked above weaker candidates. Up to three distinct snippets are kept
    so that separate termination conditions or liability limitations are not
    silently discarded.
    """

    candidates = [
        partial[field]
        for partial in partials
        if partial.get(field, {}).get("found")
    ]

    candidates = _deduplicate_candidates(
        candidates
    )

    if not candidates:
        return {
            "text": "Not found",
            "found": False,
            "confidence": 0.5,
            "grounded": None,
        }

    candidates.sort(
        key=lambda item: (
            item.get("grounded") is True,
            float(item.get("confidence", 0.0)),
        ),
        reverse=True,
    )

    selected = candidates[
        :MAX_MERGED_CLAUSES_PER_TYPE
    ]

    merged_text = "\n\n".join(
        item["text"].strip()
        for item in selected
    )

    merged_confidence = sum(
        float(item["confidence"])
        for item in selected
    ) / len(selected)

    return {
        "text": merged_text,
        "found": True,
        "confidence": round(
            merged_confidence,
            4,
        ),
        "grounded": _check_grounding(
            merged_text,
            source_text,
        ),
    }


def _build_summary_material(
    partials: list[dict[str, Any]],
    merged_clauses: dict[
        str,
        dict[str, Any],
    ],
) -> str:
    """
    Build bounded source material for the final map-reduce summary call.
    """

    section_summaries = "\n".join(
        f"- {partial['summary'].strip()}"
        for partial in partials
        if partial.get("summary")
    )

    clause_evidence = "\n".join(
        f"{field}: {merged_clauses[field]['text']}"
        for field in CLAUSE_FIELDS
    )

    return (
        "SECTION SUMMARIES:\n"
        f"{section_summaries}\n\n"
        "EXTRACTED CLAUSE EVIDENCE:\n"
        f"{clause_evidence}"
    )


# ---------------------------------------------------------------------------
# Public pipeline function
# ---------------------------------------------------------------------------

def extract_clauses_and_summary(
    contract_text: str,
    model_name: str = "gemini-3.5-flash",
    few_shot: bool = True,
) -> dict[str, Any]:
    """
    Extract the three required clause categories and contract summary.

    Parameters
    ----------
    contract_text:
        Normalized full contract text.

    model_name:
        Gemini model identifier. The main pipeline normally obtains this
        value from the GEMINI_MODEL environment variable.

    few_shot:
        Include or exclude the worked example. This supports the optional
        zero-shot versus few-shot comparison.

    Returns
    -------
    dict:
        A nested result containing:
        - termination_clause
        - confidentiality_clause
        - liability_clause
        - summary
        - summary_word_count
    """

    if not contract_text or not contract_text.strip():
        raise ValueError(
            "Contract text is empty. LLM extraction cannot run."
        )

    client = _create_client()

    system_instruction = _get_system_instruction(
        few_shot
    )

    chunks = chunk_text(
        contract_text
    )

    # Normal contract: process the complete text in one request.
    if len(chunks) == 1:
        extraction = _call_extraction(
            client=client,
            model_name=model_name,
            contract_text=chunks[0],
            system_instruction=system_instruction,
        )

        result = _postprocess(
            extraction,
            contract_text,
        )

        result["summary"] = _ensure_summary_length(
            summary=result["summary"],
            client=client,
            model_name=model_name,
            source_material=contract_text,
        )

        result["summary_word_count"] = _word_count(
            result["summary"]
        )

        return result

    # Long contract: process every chunk and merge the results.
    logger.info(
        "Contract contains %s chunks. "
        "Using map-reduce processing.",
        len(chunks),
    )

    partials: list[
        dict[str, Any]
    ] = []

    for index, chunk in enumerate(
        chunks,
        start=1,
    ):
        logger.info(
            "Processing contract chunk %s/%s.",
            index,
            len(chunks),
        )

        extraction = _call_extraction(
            client=client,
            model_name=model_name,
            contract_text=chunk,
            system_instruction=system_instruction,
        )

        partials.append(
            _postprocess(
                extraction,
                chunk,
            )
        )

    merged_clauses = {
        field: _merge_clause_candidates(
            partials,
            field,
            contract_text,
        )
        for field in CLAUSE_FIELDS
    }

    summary_material = _build_summary_material(
        partials,
        merged_clauses,
    )

    final_summary = _call_summary(
        client=client,
        model_name=model_name,
        source_material=summary_material,
    )

    final_summary = _ensure_summary_length(
        summary=final_summary,
        client=client,
        model_name=model_name,
        source_material=summary_material,
    )

    return {
        **merged_clauses,
        "summary": final_summary,
        "summary_word_count": _word_count(
            final_summary
        ),
    }


if __name__ == "__main__":
    print(
        "llm_extractor.py loaded successfully. "
        "Run the controlled one-contract smoke test after configuring .env."
    )