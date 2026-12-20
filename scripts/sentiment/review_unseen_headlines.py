"""Inspect rule matches outside the original human-reviewed headlines."""

import csv
import io
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import requests

from collector import matched_symbols
from prepare_daily_research import END, ROOT, SOURCE, START
from research_scorer import adjust_research_score
from scorer import label_for, lexicon_score, nepali_scores


def main():
    review = ROOT.parent / "outputs" / "01a255ba-fb72-7ff3-8aed-1832ed0f2862" / "ArthaVed_Sentiment_Review.xlsx"
    namespace = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(review) as workbook:
        shared = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            tree = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared = ["".join(item.itertext()) for item in tree.findall("s:si", namespace)]
        sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
        reviewed = set()
        for cell in sheet.findall(".//s:sheetData/s:row/s:c", namespace):
            ref = cell.get("r", "")
            if not ref.startswith("C") or not ref[1:].isdigit() or not 9 <= int(ref[1:]) <= 58:
                continue
            value = cell.find("s:v", namespace)
            if value is not None and value.text:
                title = shared[int(value.text)] if cell.get("t") == "s" else value.text
                reviewed.add(title.strip().casefold())
            else:
                inline = cell.find("s:is", namespace)
                if inline is not None:
                    reviewed.add("".join(inline.itertext()).strip().casefold())
    if len(reviewed) != 50:
        raise ValueError(f"Expected 50 reviewed headlines, found {len(reviewed)}")
    response = requests.get(SOURCE, timeout=45)
    response.raise_for_status()
    unseen = []
    seen = set()
    for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"), newline="")):
        title = row.get("title", "").strip()
        day = row.get("date", "")
        key = title.casefold()
        if (not START.isoformat() <= day <= END.isoformat() or not title
                or key in reviewed or key in seen or not matched_symbols(title)
                or not adjust_research_score(title, 0.5)[1]):
            continue
        seen.add(key)
        unseen.append((day, title))
    if not unseen:
        raise ValueError("No unseen rule-matching headlines found")
    scores = nepali_scores([title for _, title in unseen], local_files_only=True)
    if scores is None:
        raise RuntimeError("Nepali model unavailable")
    output = ROOT / "data" / "research_unseen_rule_headlines.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "headline", "original_score", "original_label", "experimental_score", "experimental_label", "human_label"])
        writer.writeheader()
        for (day, title), score in zip(unseen, scores):
            original_score = round(0.8 * score + 0.2 * lexicon_score(title), 4)
            revised_score, _ = adjust_research_score(title, original_score)
            writer.writerow({"date": day, "headline": title, "original_score": original_score,
                             "original_label": label_for(original_score), "experimental_score": revised_score,
                             "experimental_label": label_for(revised_score), "human_label": ""})
    print(f"[OK] Wrote {len(unseen)} unseen rule-matching headlines to {output}")


if __name__ == "__main__":
    main()
