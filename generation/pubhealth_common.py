"""Shared text utilities for Uzair's PUBHEALTH explanation-generation workflow.

Everything here is deterministic and dependency-free (standard library only) so the
same code runs in data preparation, in the Colab notebook and at inference time.

Contents
--------
clean_text            cleaning applied to every stored text field
norm_key              normalisation used only for duplicate/overlap comparisons
split_sentences       fixed English sentence splitter that preserves abbreviations
select_evidence       known-article sentence selector (top <= 3 sentences)
format_input          frozen generator prompt
"""
from __future__ import annotations

import html
import math
import re
import unicodedata

# --------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------
_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>|<!--.*?-->", re.S)
_WS_RE = re.compile(r"\s+")
# zero-width / BOM characters that are invisible but survive NFC
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)


def clean_text(text) -> str:
    """Decode HTML entities, strip markup and control characters, NFC, collapse whitespace.

    Visible punctuation, numbers, @handles and #hashtags are preserved.
    """
    if text is None:
        return ""
    s = str(text)
    s = html.unescape(s)                       # recognised named / numeric entities
    s = _TAG_RE.sub(" ", s)                     # markup such as <p>, <br/>, <a href=..>
    s = "".join(" " if unicodedata.category(ch) == "Cc" else ch for ch in s)
    s = s.translate(_INVISIBLE)
    s = unicodedata.normalize("NFC", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
})


def norm_key(text) -> str:
    """Comparison key: NFKC, curly -> straight quotes, case-fold, collapse whitespace."""
    s = unicodedata.normalize("NFKC", "" if text is None else str(text))
    s = s.translate(_QUOTE_MAP).casefold()
    return _WS_RE.sub(" ", s).strip()


# --------------------------------------------------------------------------------------
# Sentence splitting (fixed rule)
# --------------------------------------------------------------------------------------
ABBREVIATIONS = frozenset("""
mr mrs ms dr prof sr jr st mt ft vs etc al fig figs no nos vol vols pp ed eds rev
inc ltd co corp bros dept univ assn est approx min max misc
gov govt sen rep gen col lt sgt capt cmdr adm pres supt atty
jan feb mar apr jun jul aug sep sept oct nov dec
mon tue tues wed thu thur thurs fri sat sun
e.g i.e a.m p.m u.s u.k u.n u.s.a d.c n.y l.a ph.d m.d b.a m.a d.o r.n
""".split())

# candidate boundary: terminal punctuation, optional closing quotes/brackets, whitespace
_BOUNDARY_RE = re.compile(r"[.!?]+[\"'”’)\]]*\s+")
_NEXT_START_RE = re.compile(r"[\"'“‘(\[]*[A-Z0-9]")
_PREV_TOKEN_RE = re.compile(r"(\S+)$")


def _is_abbreviation(prefix: str) -> bool:
    m = _PREV_TOKEN_RE.search(prefix)
    if not m:
        return False
    token = m.group(1).lstrip("\"'(“‘[").rstrip(".").casefold()
    if token in ABBREVIATIONS:
        return True
    if len(token) == 1 and token.isalpha():          # initials: "J. Smith"
        return True
    if re.fullmatch(r"(?:[a-z]\.)+[a-z]", token):     # dotted acronyms: "U.S", "e.g"
        return True
    return False


def split_sentences(text: str) -> list[str]:
    """Split cleaned article text into sentences.

    A boundary is terminal punctuation (. ! ?) plus optional closing quotes/brackets,
    then whitespace, then a token starting with an upper-case letter or digit (after any
    opening quote/bracket). Boundaries after a known abbreviation, a single-letter initial
    or a dotted acronym ending in '.' are not split.
    """
    text = (text or "").strip()
    if not text:
        return []
    sentences, start = [], 0
    for m in _BOUNDARY_RE.finditer(text):
        end = m.end()
        if not _NEXT_START_RE.match(text, end):
            continue
        punct_end = m.start() + len(m.group(0).rstrip())
        if text[m.start()] == "." and _is_abbreviation(text[start:m.start() + 1]):
            continue
        sent = text[start:punct_end].strip()
        if sent:
            sentences.append(sent)
        start = end
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


# --------------------------------------------------------------------------------------
# Known-article evidence selector
# --------------------------------------------------------------------------------------
STOP_WORDS = frozenset("""
a about above after again against all almost also although always am among an and
another any anyone anything are aren around as at be became because become becomes been
before being below between both but by can cannot could couldn did didn do does doesn
doing don done down during each either else enough even ever every few for from further
get gets got had hadn has hasn have haven having he her here hers herself him himself his
how however i if in into is isn it its itself just least less like made make many may me
might more most much must my myself neither no nor not now of off often on once one only
or other others our ours ourselves out over own per perhaps rather really said same say
says she should shouldn since so some such than that the their theirs them themselves then
there these they this those though through thus to too under until up upon us very via
was wasn we were weren what when where whether which while who whom whose why will with
within without would wouldn yet you your yours yourself yourselves
""".split())

_TERM_RE = re.compile(r"[^\W_]+", re.UNICODE)
MIN_PREFERRED_WORDS = 5
MAX_EVIDENCE = 3

SELECTOR_DESCRIPTION = (
    "Known-article selector v1: clean main_text -> split_sentences (fixed English rule, "
    "abbreviation/initial/acronym aware) -> drop exact norm_key-duplicate sentences (keep "
    "first) -> terms = case-folded alphanumeric words, excluding a frozen stop-word list "
    "and terms of <=2 characters unless all digits -> score = |distinct claim terms shared "
    "by sentence| / sqrt(|distinct sentence terms|) (0 if sentence has no terms) -> order by "
    "(sentence has >=5 whitespace words first, score descending, article order ascending) "
    "-> take at most 3, re-ranked 1..3 in that order. sentence_index is the 0-based "
    "position in the split article (before duplicate removal)."
)


def terms(text: str) -> set[str]:
    out = set()
    for tok in _TERM_RE.findall((text or "").casefold()):
        if tok in STOP_WORDS:
            continue
        if len(tok) <= 2 and not tok.isdigit():
            continue
        out.add(tok)
    return out


def select_evidence(claim: str, article: str, k: int = MAX_EVIDENCE) -> list[dict]:
    """Return up to k ``{rank, sentence_index, text}`` dicts from ``article`` for ``claim``."""
    claim_terms = terms(claim)
    seen, candidates = set(), []
    for idx, sent in enumerate(split_sentences(article)):
        key = norm_key(sent)
        if not key or key in seen:
            continue
        seen.add(key)
        st = terms(sent)
        score = (len(claim_terms & st) / math.sqrt(len(st))) if st else 0.0
        long_enough = len(sent.split()) >= MIN_PREFERRED_WORDS
        candidates.append((0 if long_enough else 1, -score, idx, sent))
    candidates.sort()
    return [
        {"rank": r, "sentence_index": idx, "text": sent}
        for r, (_, _, idx, sent) in enumerate(candidates[:k], start=1)
    ]


# --------------------------------------------------------------------------------------
# Frozen prompt
# --------------------------------------------------------------------------------------
PROMPT_HEADER = "Explain the claim using only the evidence. State what is supported or uncertain."


def _evidence_texts(evidence) -> list[str]:
    items = list(evidence or [])
    if items and isinstance(items[0], dict):
        items = [e["text"] for e in sorted(items, key=lambda e: e.get("rank", 0))]
    return [str(t) for t in items[:MAX_EVIDENCE]]


def format_input(claim: str, evidence) -> str:
    """Frozen generator input. ``evidence``: ranked dicts or a list of sentence strings."""
    lines = [PROMPT_HEADER, f"Claim: {claim}", "Evidence:"]
    lines += [f"{i}. {t}" for i, t in enumerate(_evidence_texts(evidence), start=1)]
    lines.append("Explanation:")
    return "\n".join(lines)
