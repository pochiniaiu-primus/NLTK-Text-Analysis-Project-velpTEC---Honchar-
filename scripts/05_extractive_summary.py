from pathlib import Path
from src.preprocessing import read_text
from src.summarize import SummarizeConfig, build_word_freqs, score_sentences, select_top_k


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "climate_science.txt"
    out_txt = root / "outputs" / "summary_v1.txt"

    text = read_text(data_path)

    cfg = SummarizeConfig(
        language="english",
        extra_stop={"e.g.", "etc.", "figure", "also"},
        keep_hyphens=True,
        top_k=5,
    )

    freqs = build_word_freqs(text, cfg)
    sents, scores = score_sentences(text, cfg, freqs)
    top = select_top_k(sents, scores, cfg.top_k)

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(top), encoding="utf-8")

    print(f"Total sentences: {len(sents)}")
    print(f"Top-{cfg.top_k} summary written to: {out_txt}")
    print("\n--- SUMMARY (v1) ---")
    for i, s in enumerate(top, 1):
        print(f"{i}. {s}")


if __name__ == "__main__":
    main()
