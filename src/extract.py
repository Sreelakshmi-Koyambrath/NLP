"""
extract.py - Named entity recognition + rule-based relation extraction.

NER: spaCy en_core_web_sm (CNN-based, fast on CPU). We keep the entity types
useful for financial investigation.

Relations: pattern-based. In a 10-K, "we" = the filing company, so for every
sentence that (a) contains another organisation and (b) contains a relation
keyword, we create a triple:
    (filing company, relation, other organisation)
e.g. NVIDIA 10-K: "We utilize foundries, such as TSMC and Samsung"
     -> (NVIDIA, supplied_by, TSMC), (NVIDIA, supplied_by, Samsung)

Limitation (for the report): keyword rules miss relations phrased
differently and can attach the wrong relation when a sentence mentions
several. Precision should be checked on a sample.
"""

import re

import spacy

KEEP_LABELS = {"ORG", "PERSON", "GPE", "PRODUCT", "MONEY", "PERCENT", "DATE", "LAW"}

TICKER_TO_NAME = {"AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA",
                  "TSLA": "Tesla", "AMZN": "Amazon"}

# Map common long names / variants to one canonical name.
ALIASES = {
    "taiwan semiconductor manufacturing": "TSMC",
    "tsmc": "TSMC",
    "hon hai precision industry": "Foxconn",
    "hon hai": "Foxconn",
    "foxconn": "Foxconn",
    "samsung electronics": "Samsung",
    "samsung": "Samsung",
    "sk hynix": "SK Hynix",
    "micron technology": "Micron",
    "micron": "Micron",
    "amazon web services": "AWS",
    "aws": "AWS",
    "apple": "Apple",
    "microsoft": "Microsoft",
    "nvidia": "NVIDIA",
    "tesla": "Tesla",
    "amazon": "Amazon",
    "openai": "OpenAI",
    "panasonic": "Panasonic",
}

# Organisations that are noise, not business partners.
ORG_STOPLIST = {"sec", "gaap", "u.s. gaap", "fasb", "irs", "board", "company", "the company",
                "nasdaq", "ceo", "cfo", "form 10-k", "item", "the board", "esg", "ghg"}

# A relation object must look like a real company: either a known name
# (ALIASES) or an entity written with a corporate suffix. This trades recall
# for precision: legal "defined terms" like "Participant" or "Plan" are
# tagged ORG by spaCy but are not business partners.
CORP_SUFFIX = re.compile(r"\b(inc|corp|corporation|ltd|limited|llc|plc|co|ag|se|n\.v|s\.a|gmbh)\.?$", re.I)
KNOWN = set(ALIASES.values())


def is_company_like(raw, normalized):
    return normalized in KNOWN or bool(CORP_SUFFIX.search(raw.strip(" .,")))


# relation -> keywords (checked in this order; first match wins)
# "competitor" is checked FIRST. Measured error: NVIDIA's 10-K says "Our current
# competitors include: suppliers and licensors of ... GPUs ... such as AMD, Huawei,
# and Intel". With supplied_by first, AMD/Intel/Alphabet became NVIDIA "suppliers".
RELATIONS = [
    ("competitor", ["compet"]),
    ("supplied_by", ["supplier", "foundr", "contract manufactur", "manufactured by",
                     "purchase memory", "sourced from", "suppl"]),
    ("acquired", ["acquire", "acquisition", "merger"]),
    ("invested_in", ["invest in", "investment in", "stake in"]),
    ("partner", ["partner", "collaborat", "alliance", "joint venture"]),
    ("customer", ["customer"]),
]

_nlp = None


def get_nlp():
    global _nlp
    if _nlp is None:
        # Use the fast sentence splitter ("senter") instead of the full parser.
        _nlp = spacy.load("en_core_web_sm", exclude=["lemmatizer"], disable=["parser"])
        _nlp.enable_pipe("senter")
    return _nlp


def normalize_org(name):
    n = name.lower().strip(" .,'’\"")
    n = re.sub(r"^the\s+", "", n)
    n = re.sub(r"[,.]?\s*(inc|corp|corporation|co|ltd|limited|llc|plc|company)\.?$", "", n).strip()
    for key, canon in ALIASES.items():
        if n.startswith(key):
            return canon
    # Unknown company: keep original casing, drop "The" and the legal suffix.
    clean = re.sub(r"^the\s+", "", name.strip(" .,'’\""), flags=re.I)
    clean = re.sub(r"[,.]?\s*(Inc|Corp|Corporation|Co|Ltd|Limited|LLC|plc|Company)\.?$", "",
                   clean, flags=re.I)
    return clean.strip(" ,.")


def find_relation(sentence):
    s = sentence.lower()
    for rel, keywords in RELATIONS:
        if any(k in s for k in keywords):
            return rel
    return None


def extract(chunks, company_ticker):
    """
    chunks: list of {"chunk_id", "text"}
    Returns (entities, relations):
      entities : [(chunk_id, text, label)]
      relations: [(subject, relation, object, chunk_id, sentence)]
    """
    subject = TICKER_TO_NAME.get(company_ticker, company_ticker)
    entities, relations = [], []
    nlp = get_nlp()
    texts = (c["text"] for c in chunks)
    for chunk, doc in zip(chunks, nlp.pipe(texts, batch_size=64)):
        cid = chunk["chunk_id"]
        for ent in doc.ents:
            if ent.label_ in KEEP_LABELS:
                text = normalize_org(ent.text) if ent.label_ == "ORG" else ent.text.strip()
                entities.append((cid, text, ent.label_))

        overlap = chunk.get("overlap_chars", 0)
        for sent in doc.sents:
            if sent.start_char < overlap:      # repeated from the previous chunk (see chunking.py)
                continue
            orgs = {normalize_org(e.text) for e in sent.ents
                    if e.label_ == "ORG" and is_company_like(e.text, normalize_org(e.text))}
            orgs = {o for o in orgs if o.lower() not in ORG_STOPLIST
                    and o != subject and len(o) > 1}
            if not orgs:
                continue
            rel = find_relation(sent.text)
            if rel:
                for o in orgs:
                    relations.append((subject, rel, o, cid, sent.text.strip()[:500]))
    return entities, relations
