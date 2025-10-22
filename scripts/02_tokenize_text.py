from pathlib import Path

# Import our new tokenization utilities
from src.tokenization import normalize_whitespace, word_tokens_raw, preview_list

# Import helpers from preprocessing (built in the previous section)
from src.preprocessing import read_text, build_stopword_set, tokenize_words_clean


def main() -> None:
    # Resolve the data file path relative to this script
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read raw text from disk
    raw_text = read_text(data_path)

    # Normalize only whitespace to reduce formatting noise
    normalized = normalize_whitespace(raw_text)

    # Get raw tokens (includes punctuation)
    raw = word_tokens_raw(normalized, language="english")

    # Build stopwords (reuse our previous extra fillers if you like)
    extra = {"e.g.", "etc.", "figure", "also"}
    stops = build_stopword_set(language="english", extra=extra)

    # Get cleaned tokens (lowercase, no stopwords, drop pure punctuation, keep hyphens)
    clean = tokenize_words_clean(
        text=normalized,
        language="english",
        stopword_set=stops,
        keep_hyphens=True,
    )

    # Print short diagnostics for both raw and clean tokenization
    print("[RAW]   " + preview_list(raw, limit=30))
    print("[CLEAN] " + f"{len(clean)} clean tokens. First 30: " + ", ".join(clean[:30]))


if __name__ == "__main__":
    main()
