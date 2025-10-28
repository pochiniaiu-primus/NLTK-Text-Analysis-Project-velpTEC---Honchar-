from pathlib import Path

from src.preprocessing import read_text
from src.tokenization import TokenizationConfig, tokenize_with_config
from src.frequencies import CountConfig, count_with_config, build_counts_report


def main() -> None:
    # Resolve file paths
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"
    out_csv = root / "outputs" / "word_counts_lemma.csv"

    # Read input text
    text = read_text(data_path)

    # Tokenization config
    tok_cfg = TokenizationConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=False,   # ok either way for your current cleaner
        strip_poss=True,
        keep_numbers=False,
        min_len=3,
        allow_alphanum=True,
    )

    # Get tokens
    tokens = tokenize_with_config(text, tok_cfg)

    # Counting config
    cnt_cfg = CountConfig(
        use_lemmatization=True,
        top_n=25,
        export_csv=out_csv,
        norm_mode="max",  # use "total" if you need shares to sum to 100%
    )

    # Run the counting pipeline
    rows = count_with_config(tokens, cnt_cfg)

    # Print final report
    print(build_counts_report(rows, top_n=cnt_cfg.top_n))
    print(f"\nSaved CSV: {out_csv}")

    # === Read back the EXACT path we saved ===
    import pandas as pd
    df = pd.read_csv(out_csv)  # <- fixed: use out_csv, not a bare relative string

    # Quick sanity prints (optional)
    print(df.head())
    print(len(df))
    print("Rel sum (total):", round(df["relative"].sum(), 6))     # ~1.0 only for norm_mode="total"
    print("Rel max:", df["relative"].max())                        # 1.0 for norm_mode="max"
    print(df.sort_values(["count", "token"], ascending=[False, True]).head(25))


if __name__ == "__main__":
    main()
