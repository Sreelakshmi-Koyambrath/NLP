"""
chunking.py - Split page text into overlapping chunks for retrieval.

Why chunk?
  - A 10-K is ~60,000 words. Retrieval must return small, focused passages.
  - Embedding models have an input limit (often 256-512 tokens).

Method: sentence-aware packing.
  Split into sentences, then add sentences to a chunk until it reaches
  CHUNK_WORDS. The next chunk starts with the last OVERLAP_WORDS words of
  the previous one, so a fact that crosses a boundary is not lost.

CHUNK_WORDS and OVERLAP_WORDS are experiment parameters for part G.
"""

import re

CHUNK_WORDS = 250
OVERLAP_WORDS = 40

# Split after . ! ? followed by whitespace + capital letter, or at line breaks.
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+")


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(text) if s and s.strip()]


def _chunk_text(text, chunk_words, overlap_words):
    """Returns [(chunk_text, n_overlap_words)]: how many leading words repeat the previous chunk."""
    chunks, current, n_overlap = [], [], 0
    for sent in split_sentences(text):
        words = sent.split()
        if current and len(current) + len(words) > chunk_words:
            chunks.append((" ".join(current), n_overlap))
            current = current[-overlap_words:] if overlap_words else []
            n_overlap = len(current)
        current.extend(words)
    if current:
        chunks.append((" ".join(current), n_overlap))
    return chunks


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    return [c for c, _ in _chunk_text(text, chunk_words, overlap_words)]


def chunk_pages(pages, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """
    pages from a loader -> list of {"text", "page", "chunk_no", "overlap_chars"}.
    overlap_chars = length of the repeated start of the chunk. The overlap ends at a
    sentence boundary of the previous chunk, so every sentence that STARTS inside it is
    already complete in the previous chunk. extract.py skips those for relations:
    otherwise a cut-off fragment (e.g. a competitor list without the words
    "Our competitors include:") is read without its context.
    """
    out = []
    for p in pages:
        for c, n_ov in _chunk_text(p["text"], chunk_words, overlap_words):
            ov_chars = len(" ".join(c.split()[:n_ov])) if n_ov else 0
            out.append({"text": c, "page": p["page"], "chunk_no": len(out),
                        "overlap_chars": ov_chars})
    return out
