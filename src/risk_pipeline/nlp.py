"""Domain-specific text normalization and structuralization."""
from __future__ import annotations

import re

import pandas as pd

PATTERNS = {
    "nlp_sanctions_flag": r"\b(?:sanction|watchlist|screening match)\b",
    "nlp_adverse_media_flag": r"\b(?:adverse media|negative news|reputational concern)\b",
    "nlp_shell_company_flag": r"\b(?:shell company|opaque ownership|nominee director)\b",
    "nlp_urgent_language_flag": r"\b(?:urgent|immediate|rush|expedite)\b",
    "nlp_cash_intensive_flag": r"\b(?:cash intensive|cash-heavy|large cash)\b",
    "nlp_pep_mention_flag": r"\b(?:politically exposed|pep)\b",
    "nlp_source_verified_flag": r"\b(?:source of funds verified|income evidence confirmed)\b",
    "nlp_incomplete_docs_flag": r"\b(?:incomplete|missing document|not provided)\b",
}


def normalize_text(text: pd.Series) -> pd.Series:
    """Lowercase text, remove non-semantic punctuation, and collapse whitespace."""
    normalized = text.fillna("").astype(str).str.lower()
    normalized = normalized.str.replace(r"[^a-z0-9\s-]", " ", regex=True)
    return normalized.str.replace(r"\s+", " ", regex=True).str.strip()


def extract_structured_text_features(text: pd.Series) -> pd.DataFrame:
    """Convert compliance narratives into auditable binary and count features."""
    normalized = normalize_text(text)
    features = {
        name: normalized.str.contains(pattern, regex=True, flags=re.IGNORECASE).astype(int)
        for name, pattern in PATTERNS.items()
    }
    result = pd.DataFrame(features, index=text.index)
    result["nlp_note_word_count"] = normalized.str.split().str.len().fillna(0).astype(int)
    result["normalized_compliance_note"] = normalized
    return result
