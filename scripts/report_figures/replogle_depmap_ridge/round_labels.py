"""Round Figure 6 mean labels while preserving the cleaned editable deck."""
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
from zipfile import ZipFile

from lxml import etree

ROOT = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve()
BUILD = ROOT / ".build"
SOURCE = ROOT / "deliverables/Replogle performance with DepMap ridge (clean labels).pptx"
BACKUP = BUILD / "before_3sigfig.pptx"
OUTPUT = ROOT / "deliverables/Replogle performance with DepMap ridge (3 sigfigs).pptx"
FIGURE_DATA = ROOT / "source/figure_data.json"
NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
LABELS = ".//c:dLbls/c:dLbl/c:tx//a:t"


def read_chart_order(deck):
    part = PurePosixPath("ppt/slides/slide1.xml")
    slide = etree.fromstring(deck.read(str(part)))
    rels = etree.fromstring(deck.read(str(part.parent / "_rels" / (part.name + ".rels"))))
    targets = {rel.get("Id"): rel.get("Target") for rel in rels}
    order = []
    for key in slide.xpath(".//c:chart/@r:id", namespaces=NS):
        target = targets[key]
        order.append(target.lstrip("/") if target.startswith("/") else posixpath.normpath(
            posixpath.join(str(part.parent), target)
        ))
    return order


def verify_label_only(original, revised, chart_parts):
    assert set(original.namelist()) == set(revised.namelist())
    for name in original.namelist():
        if name not in chart_parts:
            assert original.read(name) == revised.read(name), name
            continue
        before = etree.fromstring(original.read(name))
        after = etree.fromstring(revised.read(name))
        old_labels = before.xpath(LABELS, namespaces=NS)
        new_labels = after.xpath(LABELS, namespaces=NS)
        assert len(old_labels) == len(new_labels) == 4
        for old, new in zip(old_labels, new_labels, strict=True):
            new.text = old.text
        assert etree.tostring(before, method="c14n") == etree.tostring(after, method="c14n"), name


def main():
    source_bytes = SOURCE.read_bytes()
    receipt = json.loads((BUILD / "clean-labels-verification.json").read_text())
    assert sha256(source_bytes).hexdigest() == receipt["powerpoint_sha256"]
    with BACKUP.open("xb") as saved:
        saved.write(source_bytes)
    metrics = json.loads(FIGURE_DATA.read_text())["metrics"]
    changes = []
    with ZipFile(BACKUP) as original:
        parts = read_chart_order(original)
        assert len(set(parts)) == len(metrics) == 4
        chart_metrics = dict(zip(parts, metrics, strict=True))
        with ZipFile(OUTPUT, "x") as revised:
            for item in original.infolist():
                raw = original.read(item.filename)
                if item.filename in chart_metrics:
                    chart = etree.fromstring(raw)
                    metric = chart_metrics[item.filename]
                    models = {estimate["name"]: estimate for estimate in metric["estimates"]}
                    for series in chart.xpath(".//c:ser[c:dLbls/c:dLbl]", namespaces=NS):
                        name, = series.xpath("c:tx//c:v/text()", namespaces=NS)
                        estimate = models.pop(name)
                        label, = series.xpath(LABELS, namespaces=NS)
                        assert label.text == estimate["label"], (metric["key"], name, label.text)
                        formatted = format(estimate["mean"], "#.3g")
                        if label.text != formatted:
                            changes.append((metric["key"], name, label.text, formatted))
                            label.text = formatted
                    assert not models
                    if changes and any(change[0] == metric["key"] for change in changes):
                        raw = etree.tostring(chart, encoding="UTF-8", xml_declaration=True)
                revised.writestr(copy(item), raw)
    with ZipFile(BACKUP) as original, ZipFile(OUTPUT) as revised:
        verify_label_only(original, revised, parts)
    print(json.dumps(changes, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
