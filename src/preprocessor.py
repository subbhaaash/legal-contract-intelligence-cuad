"""
preprocessor.py
---------------
Cleans raw contract text before it is sent to the LLM.

Raw CUAD PDFs may contain:
- repeated spaces and line breaks caused by PDF layout
- page numbers and repeated headers or footers
- SEC-style source headers inserted between legal sentences
- stray control characters

The module also handles unusually large contracts by splitting them on
paragraph boundaries while keeping normal contracts in a single chunk.
"""

import re


# A conservative character limit for each LLM request.
# Most CUAD contracts remain in one chunk. Only unusually long contracts
# are divided into multiple chunks.
MAX_CHARS_PER_CHUNK = 60_000


def normalize_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving meaningful paragraph boundaries.

    Parameters
    ----------
    text:
        Raw text extracted from a contract PDF.

    Returns
    -------
    str:
        Cleaned contract text suitable for clause extraction.

    Notes
    -----
    This function removes layout noise only. It must not rewrite, summarize,
    or otherwise change genuine contractual language.
    """

    if not isinstance(text, str):
        raise TypeError("normalize_text expects a string.")

    if not text:
        return ""

    # Normalize Windows and older Mac line endings first so that all later
    # regular expressions operate on a consistent newline representation.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters while retaining tabs/newlines
    # that are handled separately below.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        " ",
        text,
    )

    # Remove common page counters, for example:
    # "Page 3 of 12"
    text = re.sub(
        r"\bPage\s+\d+\s+of\s+\d+\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # Remove repeated SEC/CUAD page headers such as:
    # "20 SOURCE: DIGITAL CINEMA DESTINATIONS CORP. S-1 12/20/2011"
    #
    # The expression is line-anchored so genuine contractual references to
    # a "source" inside ordinary sentences are not removed.
    text = re.sub(
        r"(?im)^\s*\d+\s+SOURCE:\s+.*$",
        "",
        text,
    )

    # Remove trailing horizontal whitespace at line endings.
    text = re.sub(
        r"[ \t]+\n",
        "\n",
        text,
    )

    # Collapse repeated spaces and tabs without destroying paragraph breaks.
    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    # Reduce three or more consecutive blank lines to one paragraph break.
    text = re.sub(
        r"\n\s*\n\s*\n+",
        "\n\n",
        text,
    )

    return text.strip()


def chunk_text(
    text: str,
    max_chars: int = MAX_CHARS_PER_CHUNK,
) -> list[str]:
    """
    Split unusually long contract text on paragraph boundaries.

    Normal contracts remain in one chunk. Long contracts are divided into
    chunks whose approximate size stays below ``max_chars``.

    Parameters
    ----------
    text:
        Normalized contract text.

    max_chars:
        Maximum preferred number of characters in each chunk.

    Returns
    -------
    list[str]:
        One or more non-empty contract chunks.
    """

    if not isinstance(text, str):
        raise TypeError("chunk_text expects a string.")

    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")

    text = text.strip()

    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        proposed_length = (
            len(current)
            + len(paragraph)
            + (2 if current else 0)
        )

        if proposed_length > max_chars:
            if current:
                chunks.append(current.strip())

            current = paragraph
        else:
            current = (
                f"{current}\n\n{paragraph}"
                if current
                else paragraph
            )

    if current:
        chunks.append(current.strip())

    return chunks