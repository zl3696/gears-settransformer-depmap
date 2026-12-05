"""Check the saved native charts against their source, SD endpoints, and workbooks."""
from decimal import Decimal
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import hashlib
import json
import posixpath
import re

from lxml import etree as ET
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

ROOT = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve()
DATA = json.loads((ROOT / "source" / "figure_data.json").read_text())
DECK = ROOT / "deliverables" / "Norman response performance.pptx"
NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
C = "{" + NS["c"] + "}"
R = "{" + NS["r"] + "}"
PRECISION = Decimal("0.000000000001")


def canonical(num):
    return Decimal(str(num)).quantize(PRECISION)


def validate_axis(axis, metric):
    assert Decimal(axis.find(C + "scaling/" + C + "min").get("val")) == Decimal(str(metric["min"]))
    assert Decimal(axis.find(C + "scaling/" + C + "max").get("val")) == Decimal(str(metric["max"]))
    assert axis.find(C + "numFmt").get("formatCode") == metric["tick_format"]
    assert axis.find(C + "numFmt").get("sourceLinked") == "0"


def workbook_for(deck, chart_part, chart):
    part = PurePosixPath(chart_part)
    relations = ET.fromstring(deck.read(str(part.parent / "_rels" / (part.name + ".rels"))))
    link_id = chart.find(C + "externalData").get(R + "id")
    target, = relations.xpath("./rel:Relationship[@Id=$link]/@Target", link=link_id, namespaces=NS)
    workbook_path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(
        posixpath.join(str(part.parent), target)
    )
    return load_workbook(BytesIO(deck.read(workbook_path)), data_only=True), workbook_path


def values(series, element, workbook):
    node = series.find(C + element + "/" + C + "numRef")
    formula = node.findtext(C + "f")
    sheet_name, cell_range = formula.rsplit("!", 1)
    sheet = workbook[sheet_name.strip("'").replace("''", "'")]
    left, top, right, bottom = range_boundaries(cell_range)
    cells = [cell for row in sheet.iter_rows(min_row=top, max_row=bottom, min_col=left, max_col=right)
             for cell in row]
    assert all(cell.font.name == "Arial" for cell in cells)
    cached = node.xpath("c:numCache/c:pt/c:v/text()", namespaces=NS)
    assert [canonical(cell.value) for cell in cells] == [canonical(value) for value in cached]
    return [canonical(value) for value in cached]


def check_labels(series, estimate):
    label, = series.xpath("c:dLbls/c:dLbl", namespaces=NS)
    assert "".join(label.xpath("c:tx//a:t/text()", namespaces=NS)) == estimate["label"]
    assert label.xpath("c:spPr/a:ln/a:noFill", namespaces=NS)
    weights = label.xpath(".//a:rPr/@b | .//a:defRPr/@b", namespaces=NS)
    assert weights and all(value == str(int(estimate["best"])) for value in weights)
    assert label.xpath(".//a:latin/@typeface", namespaces=NS)
    assert set(label.xpath(".//a:latin/@typeface", namespaces=NS)) == {"Arial"}
    for flag in ("showLegendKey", "showVal", "showCatName", "showSerName", "showPercent", "showBubbleSize"):
        assert label.find(C + flag).get("val") == "0"


metrics_report = []
with ZipFile(DECK) as deck:
    assert deck.testzip() is None
    parts = sorted(name for name in deck.namelist() if re.search(r"/charts/chart\d+\.xml$", name))
    assert len(parts) == 3
    assert sum(bool(re.fullmatch(r"ppt/slides/slide\d+\.xml", n)) for n in deck.namelist()) == 1
    workbooks = set()
    for part, metric in zip(parts, DATA["metrics"], strict=True):
        chart = ET.fromstring(deck.read(part))
        scatter = chart.find(".//" + C + "scatterChart")
        series = scatter.findall(C + "ser")
        assert len(series) == 4 * len(metric["estimates"])
        axes = chart.xpath(".//c:valAx[c:axPos/@val='b']", namespaces=NS)
        axis, = axes
        validate_axis(axis, metric)
        workbook, workbook_part = workbook_for(deck, part, chart)
        workbooks.add(workbook_part)
        assert any(
            isinstance(cell.value, str) and "Norman held-out perturbation response test" in cell.value
            for sheet in workbook for row in sheet for cell in row
        )
        for position, estimate in enumerate(metric["estimates"]):
            y = len(metric["estimates"]) - position
            lo = estimate["mean"] - estimate["sd"]
            hi = estimate["mean"] + estimate["sd"]
            expected = [
                ([lo, hi], [y, y]),
                ([lo, lo], [y - 0.085, y + 0.085]),
                ([hi, hi], [y - 0.085, y + 0.085]),
                ([estimate["mean"]], [y]),
            ]
            group = series[position * 4:position * 4 + 4]
            for item, (xs, ys) in zip(group, expected, strict=True):
                assert values(item, "xVal", workbook) == list(map(canonical, xs))
                assert values(item, "yVal", workbook) == list(map(canonical, ys))
            for helper in group[:3]:
                assert helper.find(C + "marker/" + C + "symbol").get("val") == "none"
                assert not helper.xpath("c:dLbls/c:dLbl", namespaces=NS)
            point = group[-1]
            names = point.xpath("c:tx//c:v/text()", namespaces=NS)
            assert names == [estimate["name"]]
            assert point.find(C + "marker/" + C + "symbol").get("val") == "circle"
            check_labels(point, estimate)
        metrics_report.append({
            "metric": metric["key"], "best": [row["name"] for row in metric["estimates"] if row["best"]],
            "verified_means": 5, "verified_sample_sd_intervals": 5, "borderless_editable_labels": 5,
        })
    assert len(workbooks) == 3

verification = {
    "deck_sha256": hashlib.sha256(DECK.read_bytes()).hexdigest(),
    "native_scatter_charts": 3,
    "embedded_chart_workbooks": 3,
    "chart_workbook_cache_values_match": True,
    "metrics": metrics_report,
}
(ROOT / ".build" / "numerical-validation.json").write_text(json.dumps(verification, indent=2) + "\n")
print("Verified three native charts, three linked workbooks, 15 means, 15 whiskers, and three bold labels.")
