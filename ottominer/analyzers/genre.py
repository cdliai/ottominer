import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import Counter, defaultdict

from .base import AnalyzedDocument

logger = logging.getLogger(__name__)


def _load_json(filename: str) -> dict:
    data_path = Path(__file__).parent.parent / "fdata" / filename
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Could not load {filename}: {e}")
        return {}


def _flatten(data: dict) -> Set[str]:
    """Recursively flatten a nested dict of lists into a flat set of strings."""
    result = set()
    for v in data.values():
        if isinstance(v, list):
            result.update(s.lower() for s in v)
        elif isinstance(v, dict):
            result.update(_flatten(v))
    return result


_GENRE_DATA = _load_json("genre.json")
_FORMALITY_DATA = _load_json("formality.json")

# Circumflex vowels are written inconsistently (hünkâr / hünkar, kâtip /
# katip), so compare words with them folded to the plain vowel.
_CIRCUMFLEX = str.maketrans("âîûÂÎÛ", "aiuaiu")


def _fold(word: str) -> str:
    return word.lower().translate(_CIRCUMFLEX)


def _split_markers(markers: List[str]) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    """Split a marker list into single words and multi-word phrases.

    Phrases such as "arz ederim" or "kemal-i edep" can never equal a single
    token, so they are matched as word sequences instead. Hyphens are
    treated like spaces because the tokenizer splits on them.
    """
    singles: Set[str] = set()
    phrases: Set[Tuple[str, ...]] = set()
    for marker in markers:
        parts = tuple(p for p in re.split(r"[\s\-]+", _fold(marker)) if p)
        if len(parts) == 1:
            singles.add(parts[0])
        elif parts:
            phrases.add(parts)
    return singles, phrases


def _count_markers(
    words: List[str],
    sequence: List[str],
    singles: Set[str],
    phrases: Set[Tuple[str, ...]],
) -> int:
    """Count single-word markers in ``words`` and phrases in ``sequence``.

    ``sequence`` is the full word stream (stopwords kept, punctuation
    dropped), since phrases like "ne haber" contain stopwords. A word that
    is part of a matched phrase isn't counted again on its own ("vay be"
    is one marker, not three).
    """
    covered = [False] * len(sequence)
    phrase_count = 0
    # longest phrases first, so a phrase inside a longer one isn't double counted
    for phrase in sorted(phrases, key=len, reverse=True):
        n = len(phrase)
        for i in range(len(sequence) - n + 1):
            if tuple(sequence[i : i + n]) == phrase and not any(covered[i : i + n]):
                phrase_count += 1
                for j in range(i, i + n):
                    covered[j] = True

    absorbed = Counter(w for w, c in zip(sequence, covered) if c and w in singles)
    single_counts = Counter(w for w in words if w in singles)
    single_count = sum(
        max(0, n - absorbed.get(w, 0)) for w, n in single_counts.items()
    )
    return phrase_count + single_count


_FORMAL_MARKERS, _FORMAL_PHRASES = _split_markers(
    _FORMALITY_DATA.get("formal_markers", [])
)
_INFORMAL_MARKERS, _INFORMAL_PHRASES = _split_markers(
    _FORMALITY_DATA.get("informal_markers", [])
)

_PERSIAN_COMPOUNDS: Set[str] = {
    s.lower() for s in _GENRE_DATA.get("persian_compounds", [])
}
_ARABIC_PATTERNS: Set[str] = _flatten(_GENRE_DATA.get("arabic_patterns", {}))
_HONORIFICS: Set[str] = _flatten(_GENRE_DATA.get("honorifics", {}))
_OFFICIAL_DOCS: Set[str] = _flatten(
    {
        "od": _GENRE_DATA.get("legal_and_administrative", {}).get(
            "official_documents", []
        )
    }
)


class GenreAnalyzer:
    """
    Classifies Ottoman documents by register (formal/informal) and genre signals.

    Register is determined by the ratio of formal to informal markers from
    fdata/formality.json. Genre scores count occurrences of Persian compounds,
    Arabic patterns, honorifics, and official document markers from fdata/genre.json.
    """

    def analyze(self, doc: AnalyzedDocument) -> AnalyzedDocument:
        """
        Set doc.register and doc.genre_scores.
        Modifies and returns the same AnalyzedDocument.
        """
        tokens_lower = [t.lower() for t in doc.tokenized.filtered_tokens]

        if not tokens_lower:
            doc.register = "unknown"
            doc.genre_scores = {}
            return doc

        words = [_fold(t) for t in tokens_lower]
        sequence = [
            _fold(t) for t in doc.tokenized.tokens if any(c.isalnum() for c in t)
        ]
        formal_count = _count_markers(
            words, sequence, _FORMAL_MARKERS, _FORMAL_PHRASES
        )
        informal_count = _count_markers(
            words, sequence, _INFORMAL_MARKERS, _INFORMAL_PHRASES
        )

        if formal_count == 0 and informal_count == 0:
            doc.register = "unknown"
        elif formal_count > informal_count:
            doc.register = "formal"
        elif informal_count > formal_count:
            doc.register = "informal"
        else:
            doc.register = "mixed"

        total = len(tokens_lower)
        doc.genre_scores = {
            "persian_compound_density": sum(
                1 for t in tokens_lower if t in _PERSIAN_COMPOUNDS
            )
            / total,
            "arabic_pattern_density": sum(
                1 for t in tokens_lower if t in _ARABIC_PATTERNS
            )
            / total,
            "honorific_density": sum(1 for t in tokens_lower if t in _HONORIFICS)
            / total,
            "official_doc_density": sum(1 for t in tokens_lower if t in _OFFICIAL_DOCS)
            / total,
            "formal_marker_count": formal_count,
            "informal_marker_count": informal_count,
        }

        return doc
