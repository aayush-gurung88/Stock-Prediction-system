"""Build an ArthaVed presentation by filling the supplied PPTX template."""

from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


SOURCE = Path(r"D:\Downloads\slides.pptx")
OUTPUT = Path(__file__).resolve().parents[1] / "ArthaVed_Project_Presentation.pptx"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
ET.register_namespace("p", "http://schemas.openxmlformats.org/presentationml/2006/main")
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


SLIDES = {
    1: {
        "title": "ArthaVed",
        "body": ["NEPSE Stock Forecasting and Sentiment Analysis", "BCA Project Presentation"],
        "cover": "Group Members: [Add names and roll numbers]",
    },
    2: {
        "title": "Contents / Agenda",
        "body": ["Introduction", "Problem statement", "Motivation", "Objectives", "Key features", "Platform and development environment", "System workflow", "Conclusion"],
    },
    3: {
        "title": "Introduction",
        "body": ["ArthaVed forecasts next-day Open, High, Low, and Close prices for the NEPSE index and 18 selected companies.", "The system combines LSTM, XGBoost, and an ensemble view with a local web dashboard.", "It also provides headline-based market and company sentiment for context."],
    },
    4: {
        "title": "Problem Statement",
        "body": ["NEPSE investors often depend on manual chart reading and fragmented market information.", "Historical data, forecasts, and news signals are not available in one transparent local workflow.", "A practical academic system needs reliable data updates, clear forecasts, and visible validation."],
    },
    5: {
        "title": "Motivation",
        "body": ["Build a locally controlled tool designed for the NEPSE market.", "Reduce repetitive manual data collection and forecast generation.", "Present technical model outputs in a form that students and non-technical users can understand."],
    },
    6: {
        "title": "Objectives",
        "body": ["Generate next-trading-day OHLC forecasts with LSTM and XGBoost.", "Compare the models and provide an ensemble forecast.", "Automate data updates and publish validated results to a dashboard.", "Add relevant NEPSE news sentiment alongside the price forecast."],
    },
    7: {
        "title": "Key Features",
        "body": ["NEPSE data pipeline with completed-day validation and deduplication.", "Forecast validation for active symbols, dates, OHLC ordering, stale data, and failed steps.", "Responsive dashboard with charts, search, watchlist, model switching, and dark mode.", "ShareSansar news filtering with FinBERT and NEPSE financial-catalyst scoring.", "Windows Task Scheduler automation with logs and missed-run catch-up."],
    },
    8: {
        "title": "Platform and Development Environment",
        "body": ["Python, Pandas, NumPy, Scikit-learn, TensorFlow/Keras, and XGBoost.", "nepse-scraper for market data and ShareSansar for relevant news headlines.", "Transformers, PyTorch, and FinBERT for sentiment scoring.", "HTML, CSS, JavaScript, and Chart.js for the local dashboard.", "Windows 11, VS Code, virtual environment, and Windows Task Scheduler."],
    },
    9: {
        "title": "System Workflow",
        "body": ["1. Collect NEPSE market data after the market closes.", "2. Validate, deduplicate, and update the OHLCV CSV files.", "3. Generate LSTM, XGBoost, and ensemble forecasts.", "4. Export validated Rupee forecasts and historical chart data.", "5. Collect relevant news, score sentiment, and update the dashboard."],
    },
    10: {
        "title": "Operating Model",
        "body": ["The project runs locally and uses free, public market and news sources.", "A scheduled task starts the daily pipeline and records each step in a log.", "The dashboard reads generated JSON files, so users do not need to run models manually.", "The system is an academic decision-support tool and does not provide investment advice."],
    },
    11: {
        "title": "Conclusion",
        "body": ["ArthaVed combines automated NEPSE data updates, machine-learning forecasts, and news sentiment in one local system.", "Validation and logging improve the reliability of published dashboard results.", "Future work can expand symbol coverage, improve model evaluation, and add additional Nepal-specific market signals."],
    },
    12: {"title": "Questions / Queries", "body": ["Thank you"]},
}


def slides_in_order(archive: zipfile.ZipFile) -> list[str]:
    return sorted(
        (name for name in archive.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")),
        key=lambda name: int(re.search(r"slide(\d+)\.xml", name).group(1)),
    )


def shapes(root: ET.Element) -> list[ET.Element]:
    return root.findall(f".//{P}sp")


def replace_paragraphs(shape: ET.Element, paragraphs: list[str], bullets: bool) -> None:
    text_body = shape.find(f"{P}txBody")
    if text_body is None:
        return
    existing = text_body.findall(f"{A}p")
    if not existing:
        return
    template = existing[0]
    for paragraph in existing:
        text_body.remove(paragraph)
    for text in paragraphs:
        paragraph = copy.deepcopy(template)
        texts = paragraph.findall(f".//{A}t")
        if texts:
            texts[0].text = text
            for extra in texts[1:]:
                extra.text = ""
        else:
            run = ET.SubElement(paragraph, f"{A}r")
            ET.SubElement(run, f"{A}t").text = text
        paragraph_properties = paragraph.find(f"{A}pPr")
        if paragraph_properties is None:
            paragraph_properties = ET.Element(f"{A}pPr")
            paragraph.insert(0, paragraph_properties)
        for child in list(paragraph_properties):
            if child.tag in {f"{A}buChar", f"{A}buNone"}:
                paragraph_properties.remove(child)
        ET.SubElement(paragraph_properties, f"{A}buChar", {"char": "•"}) if bullets else ET.SubElement(paragraph_properties, f"{A}buNone")
        text_body.append(paragraph)


def build_slide(xml: bytes, index: int, body_template: ET.Element | None) -> bytes:
    root = ET.fromstring(xml)
    content = SLIDES[index]
    slide_shapes = shapes(root)
    if index == 1:
        replace_paragraphs(slide_shapes[0], [content["cover"]], False)
        replace_paragraphs(slide_shapes[1], [content["title"]], False)
        replace_paragraphs(slide_shapes[2], content["body"], False)
    else:
        replace_paragraphs(slide_shapes[0], [content["title"]], False)
        if len(slide_shapes) > 1:
            replace_paragraphs(slide_shapes[1], content["body"], True)
        elif body_template is not None:
            root.find(f".//{P}spTree").append(copy.deepcopy(body_template))
            replace_paragraphs(shapes(root)[-1], content["body"], True)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Template not found: {SOURCE}")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {OUTPUT}")
    with zipfile.ZipFile(SOURCE, "r") as source:
        slide_names = slides_in_order(source)
        if len(slide_names) != 12:
            raise ValueError(f"Expected 12 template slides, found {len(slide_names)}")
        body_template_root = ET.fromstring(source.read(slide_names[7]))
        body_template = copy.deepcopy(shapes(body_template_root)[1])
        with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as output:
            for item in source.infolist():
                data = source.read(item.filename)
                if item.filename in slide_names:
                    data = build_slide(data, slide_names.index(item.filename) + 1, body_template)
                output.writestr(item, data)
    print(OUTPUT)


if __name__ == "__main__":
    main()
