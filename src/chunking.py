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


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    chunks, current = [], []
    for sent in split_sentences(text):
        words = sent.split()
        if current and len(current) + len(words) > chunk_words:
            chunks.append(" ".join(current))
            current = current[-overlap_words:] if overlap_words else []
        current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """pages from a loader -> list of {"text", "page", "chunk_no"}."""
    out = []
    for p in pages:
        for c in chunk_text(p["text"], chunk_words, overlap_words):
            out.append({"text": c, "page": p["page"], "chunk_no": len(out)})
    return out
