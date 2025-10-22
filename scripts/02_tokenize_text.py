from pathlib import Path

from src.preprocessing import read_text, build_stopword_set, tokenize_words_clean
from src.tokenization import (
    normalize_whitespace,
    normalize_apostrophes,
    strip_possessive,
    word_tokens_raw,
    filter_tokens,
    preview_list,
)


def main() -> None:
    # Resolve data path
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read text
    raw_text = read_text(data_path)

    # Normalize whitespace to reduce formatting artifacts
    text_ws = normalize_whitespace(raw_text)

    # Normalize apostrophes to ASCII "'" so possessives are uniform
    text_norm = normalize_apostrophes(text_ws)

    # Build stopwords (with a few domain extras)
    extra = {"e.g.", "etc.", "figure", "also"}
    stops = build_stopword_set(language="english", extra=extra)

    # Clean tokens (lowercase, stopwords/punctuation removal, keep hyphens)
    clean = tokenize_words_clean(
        text=text_norm,
        language="english",
        stopword_set=stops,
        keep_hyphens=True,
    )

    # Optionally strip English possessive "'s" from tokens
    clean_no_possessive = [strip_possessive(t) for t in clean]

    # Show baseline
    print("[BASE]  " + preview_list(clean_no_possessive, limit=25))

    # Variant A: keep numbers, min_len=2, allow alphanum (default-ish)
    var_a = filter_tokens(clean_no_possessive, keep_numbers=True, min_len=2, allow_alphanum=True)
    print("[VAR A] " + preview_list(var_a, limit=25))

    # Variant B: drop numbers, min_len=3, allow alphanum (keep co2)
    var_b = filter_tokens(clean_no_possessive, keep_numbers=False, min_len=3, allow_alphanum=True)
    print("[VAR B] " + preview_list(var_b, limit=25))

    # Variant C: drop numbers, min_len=3, allow only pure letters (drop co2)
    var_c = filter_tokens(clean_no_possessive, keep_numbers=False, min_len=3, allow_alphanum=False)
    print("[VAR C] " + preview_list(var_c, limit=25))


if __name__ == "__main__":
    main()
