"""
classify.py - Automatic document classification (zero-shot NLI).

How zero-shot classification works:
  An NLI model answers "does sentence A imply sentence B?"
  (entailment / neutral / contradiction).
  We set A = the start of the document, and B = "This text is from <label>."
  for every candidate label. The label with the highest entailment
  probability wins. No labelled training data is needed.

Why this model: the same NLI model is reused later for contradiction
detection (part E) and claim verification (part F) - one model, three jobs.
Small version (~140M parameters) fits the hardware; the base version is a
model-size experiment for part G.
"""

import torch
from transformers import pipeline

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# label shown to the model -> short code stored in the database
LABELS = {
    "an annual report (10-K filing)": "10-K",
    "a sustainability or environmental report": "sustainability_report",
    "a list of reported financial numbers (structured XBRL data)": "financial_data",
    "a press release or news article": "press_release",
}

_classifier = None


def get_classifier():
    """Load the model once (first call only) and reuse it."""
    global _classifier
    if _classifier is None:
        device = 0 if torch.cuda.is_available() else -1
        _classifier = pipeline("zero-shot-classification", model=NLI_MODEL, device=device)
    return _classifier


def classify_document(chunks):
    """Classify a document from its first 3 chunks. Returns (doc_type, score)."""
    text = " ".join(c["text"] for c in chunks[:3])[:3000]
    out = get_classifier()(
        text,
        candidate_labels=list(LABELS),
        hypothesis_template="This text is from {}.",
    )
    return LABELS[out["labels"][0]], round(out["scores"][0], 3)
