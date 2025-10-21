from pathlib import Path

try:
    import nltk
    from nltk.tokenize import sent_tokenize
except Exception as exc:
    raise ImportError("NLTK is required. Install it with: pip install nltk") from exc


# Make sure 'punkt' is available for sentence tokenization
def ensure_nltk_resources() -> None:
    """
    Ensure sentence tokenizer resources and stopwords are available locally.
    Newer NLTK builds need both 'punkt' and 'punkt_tab'.
    """
    import nltk

    needed = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]

    for resource_path, download_id in needed:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(download_id, quiet=True)


# Read the entire file as UTF-8 text
def read_text(path: Path, encoding: str = "utf-8") -> str:
    """
    Return the full text content of a file.
    """
    return path.read_text(encoding=encoding)


# Split text into sentences using NLTK's punkt model
def split_sentences(text: str, language: str = "english") -> list[str]:
    """
    Return a list of sentence strings.
    """
    ensure_nltk_resources()
    return sent_tokenize(text, language=language)
