"""Change only the displayed means in the latest saved figure."""
from copy import copy
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

from lxml import etree

ROOT = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve()
BUILD = ROOT / ".build"
DECK = ROOT / "deliverables/replogle_transfer_performance_with_depmap_ridge.pptx"
SOURCE = ROOT / "source"
NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def select(element, expression):
    return element.xpath(expression, namespaces=NS)


def one(element, expression):
    found = select(element, expression)
    assert len(found) == 1, (expression, found)
    return found[0]


def main():
    BUILD.mkdir(exist_ok=True)
    data = json.loads((SOURCE / "figure_data.json").read_text())
    backup = BUILD / "before_3sigfig.pptx"
    candidate = BUILD / "candidate_3sigfig.pptx"
    with DECK.open("rb") as original, backup.open("xb") as preserved:
        shutil.copyfileobj(original, preserved)

    with ZipFile(backup) as original:
        slide = etree.fromstring(original.read("ppt/slides/slide1.xml"))
        rels = etree.fromstring(original.read("ppt/slides/_rels/slide1.xml.rels"))
        by_id = {rel.get("Id"): rel.get("Target").lstrip("/") for rel in rels}
        chart_parts = [by_id[chart_id] for chart_id in select(slide, ".//c:chart/@r:id")]
        expected = [
            direction["panels"][metric["key"]]
            for direction in data["directions"] for metric in data["metrics"]
        ]
        assert len(set(chart_parts)) == len(expected) == 10
        groups = dict(zip(chart_parts, expected))
        changed = 0
        with ZipFile(candidate, "x") as output:
            for info in original.infolist():
                raw = original.read(info.filename)
                if info.filename in groups:
                    chart = etree.fromstring(raw)
                    model_by_name = {model["name"]: model for model in groups[info.filename]}
                    series = select(chart, ".//c:ser[c:dLbls/c:dLbl]")
                    assert len(series) == len(model_by_name) == 5
                    restored_labels = []
                    for item in series:
                        name = one(item, "c:tx/c:v/text()")
                        model = model_by_name.pop(name)
                        label = one(item, "c:dLbls/c:dLbl//a:t")
                        assert label.text == model["label"], (name, label.text, model["label"])
                        restored_labels.append((label, label.text))
                        revised = format(model["mean"], "#.3g")
                        changed += revised != label.text
                        label.text = revised
                    assert not model_by_name
                    revised_xml = etree.tostring(chart, encoding="UTF-8", xml_declaration=True)
                    for label, text in restored_labels:
                        label.text = text
                    assert etree.tostring(chart, method="c14n") == etree.tostring(
                        etree.fromstring(raw), method="c14n"
                    )
                    raw = revised_xml
                output.writestr(copy(info), raw)
    assert changed > 0
    print(f"Verified 50 labels, with {changed} changed by three-significant-figure formatting.")


if __name__ == "__main__":
    main()
