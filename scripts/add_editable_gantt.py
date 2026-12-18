"""Replace the timeline slide with an editable 12-week ArthaVed Gantt chart."""

from __future__ import annotations

import copy
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


SOURCE = Path(__file__).resolve().parents[1] / "ArthaVed_Project_Presentation.pptx"
OUTPUT = Path(__file__).resolve().parents[1] / "ArthaVed_Project_Presentation_with_Gantt.pptx"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
ET.register_namespace("p", "http://schemas.openxmlformats.org/presentationml/2006/main")
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def element(tag: str, **attrs: str) -> ET.Element:
    return ET.Element(tag, attrs)


def add_text_body(shape: ET.Element, text: str, size: int, color: str, *, bold: bool = False, align: str = "l") -> None:
    text_body = ET.SubElement(shape, f"{P}txBody")
    ET.SubElement(text_body, f"{A}bodyPr", {"lIns": "45720", "tIns": "22860", "rIns": "45720", "bIns": "22860", "anchor": "ctr"})
    ET.SubElement(text_body, f"{A}lstStyle")
    paragraph = ET.SubElement(text_body, f"{A}p")
    ET.SubElement(paragraph, f"{A}pPr", {"algn": align, "marL": "0", "indent": "0"})
    run = ET.SubElement(paragraph, f"{A}r")
    props = ET.SubElement(run, f"{A}rPr", {"lang": "en-US", "sz": str(size * 100), "b": "1" if bold else "0"})
    ET.SubElement(props, f"{A}solidFill").append(element(f"{A}srgbClr", val=color))
    ET.SubElement(props, f"{A}latin", typeface="Arial")
    ET.SubElement(run, f"{A}t").text = text
    ET.SubElement(paragraph, f"{A}endParaRPr", {"lang": "en-US", "sz": str(size * 100)})


def add_shape(
    tree: ET.Element,
    shape_id: int,
    name: str,
    x: int,
    y: int,
    width: int,
    height: int,
    *,
    fill: str | None = None,
    line: str | None = None,
    text: str | None = None,
    text_size: int = 12,
    text_color: str = "3F3F3F",
    bold: bool = False,
    align: str = "l",
    geometry: str = "rect",
) -> ET.Element:
    shape = ET.SubElement(tree, f"{P}sp")
    nv = ET.SubElement(shape, f"{P}nvSpPr")
    ET.SubElement(nv, f"{P}cNvPr", {"id": str(shape_id), "name": name})
    ET.SubElement(nv, f"{P}cNvSpPr")
    ET.SubElement(nv, f"{P}nvPr")
    properties = ET.SubElement(shape, f"{P}spPr")
    transform = ET.SubElement(properties, f"{A}xfrm")
    ET.SubElement(transform, f"{A}off", {"x": str(x), "y": str(y)})
    ET.SubElement(transform, f"{A}ext", {"cx": str(width), "cy": str(height)})
    ET.SubElement(properties, f"{A}prstGeom", {"prst": geometry}).append(element(f"{A}avLst"))
    if fill:
        ET.SubElement(properties, f"{A}solidFill").append(element(f"{A}srgbClr", val=fill))
    else:
        ET.SubElement(properties, f"{A}noFill")
    outline = ET.SubElement(properties, f"{A}ln", {"w": "6350"})
    if line:
        ET.SubElement(outline, f"{A}solidFill").append(element(f"{A}srgbClr", val=line))
    else:
        ET.SubElement(outline, f"{A}noFill")
    if text is not None:
        add_text_body(shape, text, text_size, text_color, bold=bold, align=align)
    return shape


def set_title(shape: ET.Element) -> None:
    text_body = shape.find(f"{P}txBody")
    for paragraph in list(text_body.findall(f"{A}p")):
        text_body.remove(paragraph)
    paragraph = ET.SubElement(text_body, f"{A}p")
    props = ET.SubElement(paragraph, f"{A}pPr", {"algn": "l", "marL": "0", "indent": "0"})
    ET.SubElement(props, f"{A}buNone")
    run = ET.SubElement(paragraph, f"{A}r")
    run_props = ET.SubElement(run, f"{A}rPr", {"lang": "en-US", "sz": "2800", "b": "1"})
    ET.SubElement(run_props, f"{A}solidFill").append(element(f"{A}srgbClr", val="3F3F3F"))
    ET.SubElement(run_props, f"{A}latin", typeface="Times New Roman")
    ET.SubElement(run, f"{A}t").text = "Project Timeline"
    ET.SubElement(paragraph, f"{A}endParaRPr", {"lang": "en-US", "sz": "2800", "b": "1"})


def gantt_slide(xml: bytes) -> bytes:
    root = ET.fromstring(xml)
    tree = root.find(f".//{P}spTree")
    title = tree.find(f"{P}sp")
    set_title(title)
    for child in list(tree):
        if child.tag not in {f"{P}nvGrpSpPr", f"{P}grpSpPr", f"{P}sp"} or child is not title:
            tree.remove(child)

    # Layout units are EMUs for a 13.33 x 7.5 inch slide.
    chart_x, week_width = 3_500_000, 665_000
    grid_top, grid_bottom = 1_920_000, 5_960_000
    label_x, label_width = 120_000, 3_220_000
    row_height, bar_height = 480_000, 280_000
    shape_id = 201

    # Milestones above the grid.
    milestones = [
        (2, "Title and proposal submission"),
        (6, "Mid-term presentation"),
        (12, "Final submission and viva"),
    ]
    for week, label in milestones:
        center = chart_x + (week - 0.5) * week_width
        add_shape(tree, shape_id, f"Milestone label {week}", int(center - 700_000), 1_250_000, 1_400_000, 220_000, text=label, text_size=10, text_color="E5775B", bold=True, align="ctr")
        shape_id += 1
        add_shape(tree, shape_id, f"Milestone {week}", int(center - 110_000), 1_550_000, 220_000, 220_000, fill="E5775B", geometry="diamond")
        shape_id += 1

    # Weekly grid and labels.
    for week in range(13):
        x = chart_x + week * week_width
        add_shape(tree, shape_id, f"Week grid {week + 1}", x, grid_top, 9_000, grid_bottom - grid_top + 20_000, fill="E5E1D8")
        shape_id += 1
        if week < 12:
            add_shape(tree, shape_id, f"Week {week + 1}", x, 6_080_000, week_width, 220_000, text=f"W{week + 1}", text_size=11, text_color="555555", bold=True, align="ctr")
            shape_id += 1
    add_shape(tree, shape_id, "Timeline baseline", chart_x, 5_950_000, 12 * week_width, 12_000, fill="DEDAD1")
    shape_id += 1

    tasks = [
        ("Requirements and proposal", 1, 2, "315F54"),
        ("Data pipeline and storage", 2, 3, "78A195"),
        ("Forecast model development", 3, 5, "315F54"),
        ("Dashboard design and integration", 4, 6, "78A195"),
        ("Validation and automation", 6, 8, "315F54"),
        ("Sentiment analysis module", 8, 9, "78A195"),
        ("Testing and revision", 9, 10, "315F54"),
        ("Documentation and final presentation", 10, 12, "78A195"),
    ]
    for row, (label, start, end, color) in enumerate(tasks):
        y = grid_top + 60_000 + row * row_height
        add_shape(tree, shape_id, f"Task label {row + 1}", label_x, y - 10_000, label_width, 300_000, text=label, text_size=12, text_color="4B4B4B", align="r")
        shape_id += 1
        x = chart_x + (start - 1) * week_width
        width = (end - start + 1) * week_width
        add_shape(tree, shape_id, f"Task bar {row + 1}", x, y, width, bar_height, fill=color)
        shape_id += 1

    add_shape(tree, shape_id, "Timeline note", 1_200_000, 6_410_000, 9_800_000, 170_000, text="Editable project plan: adjust tasks, weeks, colours, and milestones to match your academic calendar.", text_size=9, text_color="777777", align="ctr")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Source deck not found: {SOURCE}")
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {OUTPUT}")
    with zipfile.ZipFile(SOURCE, "r") as source, zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as output:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == "ppt/slides/slide9.xml":
                content = gantt_slide(content)
            output.writestr(item, content)
    print(OUTPUT)


if __name__ == "__main__":
    main()
