"""Set explicit scatter chart layout, text, and axis defaults for PowerPoint."""
from copy import copy
import os
from pathlib import Path
from zipfile import ZipFile
import re

from lxml import etree as ET

BUILD = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve() / ".build"
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
CHART = re.compile(r"ppt/slides/charts/chart\d+\.xml")
FLAGS = ("showLegendKey", "showVal", "showCatName", "showSerName", "showPercent", "showBubbleSize")


def set_flags(owner):
    for flag in FLAGS:
        child = owner.find(C + flag)
        if child is not None:
            owner.remove(child)
    for flag in FLAGS:
        ET.SubElement(owner, C + flag, val="0")


def tune_chart(raw):
    chart = ET.fromstring(raw)
    plot = chart.find(".//" + C + "plotArea")
    previous = plot.find(C + "layout")
    if previous is not None:
        plot.remove(previous)
    layout = ET.Element(C + "layout")
    manual = ET.SubElement(layout, C + "manualLayout")
    ET.SubElement(manual, C + "layoutTarget", val="inner")
    for dimension in ("x", "y", "w", "h"):
        ET.SubElement(manual, C + dimension + "Mode", val="factor")
    for dimension, value in {"x": "0.02", "y": "0.025", "w": "0.96", "h": "0.86"}.items():
        ET.SubElement(manual, C + dimension, val=value)
    plot.insert(0, layout)
    for axis in plot.findall(C + "valAx"):
        fmt = axis.find(C + "numFmt")
        if fmt is not None:
            fmt.set("sourceLinked", "0")
        for name in ("crosses", "crossesAt"):
            old = axis.find(C + name)
            if old is not None:
                axis.remove(old)
        axis.find(C + "crossAx").addnext(ET.Element(C + "crosses", val="min"))
    for series in plot.findall(".//" + C + "ser"):
        labels = series.find(C + "dLbls")
        if labels is None:
            labels = ET.Element(C + "dLbls")
            series.find(C + "xVal").addprevious(labels)
        set_flags(labels)
        for label in labels.findall(C + "dLbl"):
            set_flags(label)
            shape = label.find(C + "spPr")
            assert shape.find(A + "ln/" + A + "noFill") is not None
            for body in label.findall(".//" + A + "bodyPr"):
                for key, value in {"wrap": "none", "lIns": "0", "rIns": "0"}.items():
                    body.set(key, value)
    return ET.tostring(chart, encoding="UTF-8", xml_declaration=True, standalone=True)


with ZipFile(BUILD / "draft.pptx") as source, ZipFile(BUILD / "candidate.pptx", "w") as target:
    chart_count = 0
    for member in source.infolist():
        payload = source.read(member)
        if CHART.fullmatch(member.filename):
            payload = tune_chart(payload)
            chart_count += 1
        target.writestr(copy(member), payload)
    assert chart_count == 3
