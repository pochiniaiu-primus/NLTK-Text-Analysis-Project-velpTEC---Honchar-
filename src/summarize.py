from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Literal

# Reuse simple tokenization from preprocessing
from src.preprocessing import tokenize_words_clean, split_sentences, build_stopword_set
from src.frequencies import safe_lemmatize  # soft, best-effort lemmatizer


@dataclass
class SummarizeConfig:
    language: str = "english"
    extra_stop: Optional[set[str]] = None
    keep_hyphens: bool = False
    top_k: Optional[int] = 5
    ratio: Optional[float] = None
    norm_mode: Literal["total", "max"] = "total"
    min_sent_chars: int = 25
    use_lemmatization: bool = False  # NEW


def _normalize(counter: Counter, mode: str) -> Dict[str, float]:
    if not counter:
        return {}
    if mode == "max":
        m = max(counter.values()) or 1
        return {tok: cnt / m for tok, cnt in counter.items()}
    # "total"
    total = sum(counter.values()) or 1
    return {tok: cnt / total for tok, cnt in counter.items()}


def build_word_freqs(text: str, cfg: SummarizeConfig) -> Dict[str, float]:
    """Build normalized word frequencies for the whole document according to cfg.norm_mode ('total' or 'max')."""
    stops = build_stopword_set(cfg.language, cfg.extra_stop)
    tokens = tokenize_words_clean(
        text, language=cfg.language, stopword_set=stops, keep_hyphens=cfg.keep_hyphens
    )
    if cfg.use_lemmatization and cfg.language == "english":
        tokens = safe_lemmatize(tokens, language=cfg.language)
    counter = Counter(tokens)
    return _normalize(counter, cfg.norm_mode)


def score_sentences(text: str, cfg: SummarizeConfig, freqs: Dict[str, float]) -> Tuple[List[str], List[float]]:
    """
    Return (sentences, scores) where score is sum of token weights present in a sentence.
    """
    sents = split_sentences(text, language=cfg.language)
    stops = build_stopword_set(cfg.language, cfg.extra_stop)
    scores: List[float] = []

    for s in sents:
        # Optionally skip ultra-short sentences (titles, fragments)
        if len(s.strip()) < cfg.min_sent_chars:
            scores.append(0.0)
            continue

        stoks = tokenize_words_clean(
            s, language=cfg.language, stopword_set=stops, keep_hyphens=cfg.keep_hyphens
        )
        if cfg.use_lemmatization and cfg.language == "english":
            stoks = safe_lemmatize(stoks, language=cfg.language)

        score = 0.0
        for t in stoks:
            score += freqs.get(t, 0.0)
        scores.append(score)

    return sents, scores


def _decide_k(n_sent: int, top_k: Optional[int], ratio: Optional[float]) -> int:
    if top_k is not None:
        return max(1, min(top_k, n_sent))
    if ratio is not None and ratio > 0:
        est = int(round(n_sent * ratio))
        return max(1, min(est, n_sent))
    return min(5, n_sent)


def select_top_k(sentences: List[str], scores: List[float], k: int) -> List[str]:
    """
    Pick top-K sentence indices by score desc, break ties by earlier index;
    then sort selected indices to keep original reading order.
    """
    k = max(1, min(k, len(sentences)))
    idxs = list(range(len(sentences)))

    # sort by (-score, +index) to break ties deterministically
    idxs.sort(key=lambda i: (-scores[i], i))

    chosen = idxs[:k]
    chosen.sort()
    return [sentences[i] for i in chosen]


def build_summary_report(n_sent: int, k: int, norm_mode: str, use_lemma: bool) -> str:
    lines = []
    lines.append(f"Sentences total: {n_sent}")
    lines.append(f"Selected: {k}")
    lines.append(f"Weighting mode: {norm_mode}")
    lines.append(f"Lemmatization: {'ON' if use_lemma else 'OFF'}")
    lines.append("")
    lines.append("Note on weighting modes:")
    lines.append("- total: token weight = count / total_tokens (sums to ~1 over vocab).")
    lines.append("- max  : token weight = count / max_count (top token gets 1.0).")
    return "\n".join(lines)
