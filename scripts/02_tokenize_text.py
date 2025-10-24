from pathlib import Path

from src.preprocessing import read_text
from src.tokenization import TokenizationConfig, tokenize_with_config, build_tokenization_report


def main() -> None:
    # Resolve data path
    data_path = Path(__file__).resolve().parents[1] / "data" / "climate_science.txt"

    # Read input
    text = read_text(data_path)

    # Define a configuration tuned for scientific prose
    cfg = TokenizationConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=True,  # keep 'climate-related'
        strip_poss=True,  # strip "'s" endings
        keep_numbers=False,  # often drop pure numbers for bag-of-words stats
        min_len=3,  # ignore tiny fragments
        allow_alphanum=True,  # keep tokens like 'co2'
    )

    # Run the pipeline and get the final tokens
    tokens = tokenize_with_config(text, cfg)

    # Print a concise report
    print(build_tokenization_report(tokens, preview_n=30))


if __name__ == "__main__":
    main()
