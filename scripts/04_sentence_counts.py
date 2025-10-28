from __future__ import annotations
from pathlib import Path

from src.preprocessing import read_text
from src.sentences import sentence_lengths, normalize_lengths, to_rows, save_csv


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"
    out_csv = root / "outputs" / "sentence_lengths.csv"

    text = read_text(data_path)
    lengths = sentence_lengths(text, language="english")
    rel = normalize_lengths(lengths, mode="max")  # „Normierung auf Maximum“
    rows = to_rows(lengths, rel)

    save_csv(rows, out_csv)

    print(f"Total sentences: {len(lengths)}")
    print("Top 5 rows (id, length, relative):")
    for r in rows[:5]:
        print(r)
    print(f"\nSaved CSV: {out_csv}")


if __name__ == "__main__":
    main()
