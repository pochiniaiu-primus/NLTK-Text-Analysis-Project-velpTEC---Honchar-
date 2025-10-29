from collections import Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# Reuse simple tokenization from preprocessing
from src.preprocessing import tokenize_words_clean, split_sentences, build_stopword_set


@dataclass
class SummarizeConfig:
    """
    Configuration for a tiny extractive summary.
    """
    language: str = "english"
    extra_stop: Optional[set[str]] = None
    keep_hyphens: bool = True
    top_k: int = 5  # how many sentences to keep (simple target)


def build_word_freqs(text: str, cfg: SummarizeConfig) -> Dict[str, float]:
    """
    Build normalized (total) word frequencies for the whole document.
    """
    stops = build_stopword_set(cfg.language, cfg.extra_stop)
    tokens = tokenize_words_clean(
        text,
        language=cfg.language,
        stopword_set=stops,
        keep_hyphens=cfg.keep_hyphens,
    )
    counter = Counter(tokens)
    total = sum(counter.values()) or 1
    return {tok: cnt / total for tok, cnt in counter.items()}


def score_sentences(text: str, cfg: SummarizeConfig, freqs: Dict[str, float]) -> Tuple[List[str], List[float]]:
    """
    Return (sentences, scores) where score is sum of token weights present in a sentence.
    """
    sents = split_sentences(text, language=cfg.language)
    stops = build_stopword_set(cfg.language, cfg.extra_stop)
    scores: List[float] = []

    for s in sents:
        stoks = tokenize_words_clean(
            s, language=cfg.language, stopword_set=stops, keep_hyphens=cfg.keep_hyphens
        )
        score = 0.0
        for t in stoks:
            score += freqs.get(t, 0.0)
        scores.append(score)

    return sents, scores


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
    chosen.sort()  # restore original order
    return [sentences[i] for i in chosen]
