"""Score cached NEPSE headlines with an extensible financial catalyst lexicon."""

from __future__ import annotations

import csv
import argparse
import re
from pathlib import Path


RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "news_raw.csv"
SCORED_PATH = Path(__file__).resolve().parents[1] / "data" / "news_scored.csv"
FINBERT_MODEL = "ProsusAI/finbert"
NEPALI_SENTIMENT_MODEL = "bhattaraisuman/nepali-sentiment-mbert"
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097f]")

CATALYST_LEXICON = {
    "bonus share": 0.75, "cash dividend": 0.65, "dividend": 0.35,
    "right share": 0.25, "profit growth": 0.70, "net profit rises": 0.70,
    "earnings growth": 0.65, "bullish": 0.60, "gains": 0.40,
    "record high": 0.55, "liquidity eases": 0.40, "rate cut": 0.45,
    "profit decline": -0.70, "net profit falls": -0.70, "loss": -0.65,
    "bearish": -0.60, "declines": -0.40, "plunges": -0.65,
    "liquidity crunch": -0.55, "rate hike": -0.45, "rights issue": 0.15,
    "profit surge": 0.75, "npl rise": -0.65, "non-performing loan": -0.65,
    "बोनस शेयर": 0.75, "नगद लाभांश": 0.65, "लाभांश": 0.35,
    "हकप्रद शेयर": 0.25, "नाफा वृद्धि": 0.70, "नाफा बढ्यो": 0.70,
    "नाफा घट्यो": -0.70, "घाटा": -0.65, "बुलिश": 0.60,
    "तरलता सहज": 0.40, "ब्याजदर घट्यो": 0.45,
    "तरलता संकट": -0.55, "ब्याजदर बढ्यो": -0.45,
}


def lexicon_score(title: str) -> float:
    """Return the NEPSE corporate-action adjustment component."""
    normalized = title.casefold()
    matches = [weight for phrase, weight in CATALYST_LEXICON.items() if phrase in normalized]
    return max(-1.0, min(1.0, sum(matches) / max(1, len(matches)))) if matches else 0.0


def label_for(score: float) -> str:
    label = "Bullish" if score > 0.15 else "Bearish" if score < -0.15 else "Neutral"
    return label


def is_nepali(title: str) -> bool:
    """Return whether a headline contains Nepali Devanagari text."""
    return bool(DEVANAGARI_PATTERN.search(title))


def transformer_scores(
    titles: list[str],
    model_id: str,
    model_name: str,
    *,
    local_files_only: bool = True,
) -> list[float] | None:
    """Return positive-minus-negative scores from a cached Transformer model.

    Scheduled runs use locally cached files only so a failed download cannot
    block the daily pipeline. A manual run can enable one-time downloading.
    """
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        model.eval()
        labels = {str(value).casefold(): int(key) for key, value in model.config.id2label.items()}
        positive_index = labels.get("positive", 2)
        negative_index = labels.get("negative", 0)
        scores = []
        for start in range(0, len(titles), 16):
            inputs = tokenizer(titles[start:start + 16], return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.inference_mode():
                probabilities = torch.softmax(model(**inputs).logits, dim=-1)
            scores.extend((row[positive_index] - row[negative_index]).item() for row in probabilities)
        return scores
    except Exception as error:
        print(f"[WARN] {model_name} unavailable; using NEPSE lexicon fallback: {error}")
        return None


def finbert_scores(titles: list[str], *, local_files_only: bool = True) -> list[float] | None:
    """Score English financial headlines with FinBERT."""
    return transformer_scores(titles, FINBERT_MODEL, "FinBERT", local_files_only=local_files_only)


def nepali_scores(titles: list[str], *, local_files_only: bool = True) -> list[float] | None:
    """Score Nepali headlines with a three-label Nepali mBERT classifier."""
    return transformer_scores(
        titles,
        NEPALI_SENTIMENT_MODEL,
        "Nepali sentiment model",
        local_files_only=local_files_only,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Score cached NEPSE news headlines.")
    parser.add_argument(
        "--allow-model-download",
        action="store_true",
        help="Allow a manual run to download FinBERT if it is not cached locally.",
    )
    args = parser.parse_args()

    rows = []
    if RAW_PATH.exists():
        with RAW_PATH.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    english_indices = [index for index, row in enumerate(rows) if not is_nepali(row.get("title", ""))]
    nepali_indices = [index for index, row in enumerate(rows) if is_nepali(row.get("title", ""))]
    english_model_scores = finbert_scores(
        [rows[index].get("title", "") for index in english_indices],
        local_files_only=not args.allow_model_download,
    ) if english_indices else []
    nepali_model_scores = nepali_scores(
        [rows[index].get("title", "") for index in nepali_indices],
        local_files_only=not args.allow_model_download,
    ) if nepali_indices else []
    model_scores = {
        index: (english_model_scores[position], "finbert_plus_nepse_lexicon")
        for position, index in enumerate(english_indices)
    } if english_model_scores is not None else {}
    if nepali_model_scores is not None:
        model_scores.update({
            index: (nepali_model_scores[position], "nepali_mbert_plus_nepse_lexicon")
            for position, index in enumerate(nepali_indices)
        })
    fieldnames = [
        "timestamp", "published_at", "collected_at", "source", "title", "url", "matched_symbols",
        "score", "label", "scoring_model",
    ]
    SCORED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORED_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            catalyst_adjustment = lexicon_score(row.get("title", ""))
            model_result = model_scores.get(index)
            if model_result is None:
                score = catalyst_adjustment
                scoring_model = "nepse_lexicon"
            else:
                base_score, scoring_model = model_result
                score = (0.8 * base_score) + (0.2 * catalyst_adjustment)
            score = round(max(-1.0, min(1.0, score)), 4)
            label = label_for(score)
            row["score"] = score
            row["label"] = label
            row["scoring_model"] = scoring_model
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    print(
        f"[OK] Scored {len(rows)} cached headline(s): "
        f"{len(english_indices)} English and {len(nepali_indices)} Nepali."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

