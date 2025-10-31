from pathlib import Path
from src.preprocessing import read_text
from src.summarize import (
    SummarizeConfig, build_word_freqs, score_sentences,
    select_top_k, build_summary_report, _decide_k
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"
    out_txt = root / "outputs" / "summary_final.txt"

    text = read_text(data_path)

    cfg = SummarizeConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=False,
        top_k=6,  # or set None and use ratio
        ratio=None,
        norm_mode="total",
        # use 'total' for proportional weights (sum≈1); switch to 'max' to emphasize top tokens
        min_sent_chars=25,
        use_lemmatization=True,
    )

    freqs = build_word_freqs(text, cfg)
    sents, scores = score_sentences(text, cfg, freqs)
    k = _decide_k(len(sents), cfg.top_k, cfg.ratio)
    top = select_top_k(sents, scores, k)

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(top), encoding="utf-8")

    print(build_summary_report(len(sents), k, cfg.norm_mode, cfg.use_lemmatization))
    print(f"\nSaved summary: {out_txt}\n")
    print("--- SUMMARY (final) ---")
    for i, s in enumerate(top, 1):
        print(f"{i}. {s}")


if __name__ == "__main__":
    main()
