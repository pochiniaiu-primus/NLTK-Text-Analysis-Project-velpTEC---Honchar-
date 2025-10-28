from __future__ import annotations
from pathlib import Path

from src.preprocessing import read_text
from src.sentences import sentence_lengths


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"

    text = read_text(data_path)
    lengths = sentence_lengths(text, language="english")

    print(f"Total sentences: {len(lengths)}")
    print(f"First 10 lengths: {lengths[:10]}")


if __name__ == "__main__":
    main()
