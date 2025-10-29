from __future__ import annotations
from pathlib import Path

from src.preprocessing import read_text
from src.sentences import (
    SentenceCountConfig,
    count_sentence_lengths_with_config,
    build_sentence_report,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"
    out_csv = root / "outputs" / "sentence_lengths.csv"

    text = read_text(data_path)

    cfg = SentenceCountConfig(
        language="english",
        norm_mode="max",      # per Stundenplan: Normierung auf Maximum
        export_csv=out_csv,
        top_n=5,
    )

    rows = count_sentence_lengths_with_config(text, cfg)
    print(build_sentence_report(rows, top_n=cfg.top_n))
    print(f"\nSaved CSV: {out_csv}")


if __name__ == "__main__":
    main()
