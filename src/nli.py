"""
nli.py - Natural language inference (NLI): do two texts agree, disagree, or neither?

Given a PREMISE (text from a document) and a HYPOTHESIS (a claim), an NLI model says:
  entailment     the premise supports the claim
  contradiction  the premise says the opposite
  neutral        the premise says nothing about it
Used in part C (task 2), part E (contradiction detection) and part F (answer verifier).
Same cross-encoder family as the document classifier in classify.py.
"""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


class NLI:
    def __init__(self, name=NLI_MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        cfg = self.model.config.id2label            # read label order from the model, never assume it
        self.labels = [cfg[i].lower() for i in range(len(cfg))]

    def predict(self, pairs, batch=32, max_length=256):
        """pairs: list of (premise, hypothesis) -> list of {'label', 'probs': {label: p}}."""
        out = []
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], padding=True,
                           truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
            for p in probs:
                d = dict(zip(self.labels, p))
                out.append({"label": max(d, key=d.get), "probs": d})
        return out
