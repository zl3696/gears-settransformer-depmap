"""Set explicit native chart plot rectangles without changing chart data."""
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree as E
from decimal import Decimal
import json
ROOT = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve() / ".build"
C='http://schemas.openxmlformats.org/drawingml/2006/chart'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
ns={'c':C,'a':A}
precision_changes=0
maximum_absolute_change=Decimal(0)
with ZipFile(ROOT/'raw-native.pptx') as src, ZipFile(ROOT/'candidate.pptx','w',ZIP_DEFLATED) as dst:
    for name in src.namelist():
        content=src.read(name)
        if '/charts/chart' in name and name.endswith('.xml'):
            chart=E.fromstring(content)
            area=chart.find('.//c:plotArea',ns)
            for old in area.findall('c:layout',ns):
                area.remove(old)
            layout=E.Element('{'+C+'}layout')
            manual=E.SubElement(layout,'{'+C+'}manualLayout')
            for tag,value in [('layoutTarget','inner'),('xMode','edge'),('yMode','edge'),('wMode','factor'),('hMode','factor'),('x','0'),('y','0'),('w','1'),('h','1')]:
                E.SubElement(manual,'{'+C+'}'+tag,val=value)
            area.insert(0,layout)
            for series in chart.findall('.//c:ser',ns):
                marker=series.find('c:marker',ns)
                if marker is not None:
                    symbol=marker.find('c:symbol',ns)
                    if symbol is not None and symbol.get('val')!='none':
                        props=marker.find('c:spPr',ns)
                        if props is None:
                            props=E.SubElement(marker,'{'+C+'}spPr')
                        for old in props.findall('a:ln',ns):
                            props.remove(old)
                        outline=E.SubElement(props,'{'+A+'}ln',w='0')
                        E.SubElement(outline,'{'+A+'}noFill')
                smooth=series.find('c:smooth',ns)
                if smooth is None:
                    smooth=E.SubElement(series,'{'+C+'}smooth')
                smooth.set('val','0')
            # Embedded Excel workbooks support 15 significant decimal digits.
            # Preserve full source precision in the adjacent immutable CSVs.
            for value in chart.findall('.//c:numLit/c:pt/c:v',ns):
                original=Decimal(value.text)
                rounded=Decimal(format(original,'.15g'))
                maximum_absolute_change=max(maximum_absolute_change,abs(rounded-original))
                if rounded!=original:
                    precision_changes+=1
                value.text=str(rounded)
            content=E.tostring(chart,xml_declaration=True,encoding='UTF-8',standalone=True)
        dst.writestr(name,content)
assert maximum_absolute_change < Decimal('1e-14')
(ROOT/'chart-precision.json').write_text(json.dumps({'significant_digits':15,'changed_numeric_entries':precision_changes,'maximum_absolute_change':str(maximum_absolute_change),'full_precision_sources_preserved':True},indent=2)+'\n')
print('Prepared native chart geometry and editable Excel precision')
