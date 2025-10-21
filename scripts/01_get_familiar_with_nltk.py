from pathlib import Path

from src.preprocessing import read_text, split_sentences


def main() -> None:
    # Build path to input text
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read raw text
    raw = read_text(data_path)

    # Split into sentences (english punkt)
    sentences = split_sentences(raw, language="english")

    # Print quick diagnostics
    print(f"Detected {len(sentences)} sentences.")
    if sentences:
        print(f"First sentence: {sentences[0]}")


if __name__ == "__main__":
    main()
