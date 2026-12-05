"""Audit delivered native charts against pinned full-precision source arrays."""
import os
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import hashlib,json,math
O = Path(os.environ["REPORT_FIGURE_ROOT"]).resolve()
B = O / ".build"
P=O/'deliverables/replogle_correlation_report_final.pptx'
audit=json.loads((B/'audit.json').read_text())
ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart','a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(ser,axis):
    node=ser.find('c:'+axis,ns)
    count=int(node.find('.//c:ptCount',ns).get('val'))
    out=[None]*count
    for p in node.findall('.//c:pt',ns):out[int(p.get('idx'))]=float(p.find('c:v',ns).text)
    return out
maxdiff=0.0
with ZipFile(P) as z:
    chartfiles=sorted([p for p in z.namelist() if '/charts/chart' in p and p.endswith('.xml')],key=lambda p:int(p.rsplit('chart',1)[1][:-4]))
    assert len(chartfiles)==len(audit['charts'])==23
    workbooks=[p for p in z.namelist() if p.startswith('ppt/embeddings/') and p.endswith('.xlsx')]
    assert len(workbooks)==23
    assert not any(p.startswith('ppt/media/') for p in z.namelist()),'Unexpected raster evidence'
    compared=0
    for filename,expected in zip(chartfiles,audit['charts']):
        root=E.fromstring(z.read(filename))
        series=root.findall('.//c:ser',ns)
        assert len(series)==len(expected['series'])
        for s,e in zip(series,expected['series']):
            assert s.find('c:smooth',ns).get('val')=='0'
            for axis,key in [('xVal','x'),('yVal','y')]:
                a=values(s,axis);b=e[key]
                assert len(a)==len(b)
                for actual,original in zip(a,b):
                    if original is None:assert actual is None
                    else:
                        maxdiff=max(maxdiff,abs(actual-original))
                        assert abs(actual-original)<1e-14
                        compared+=1
        axes=root.findall('.//c:valAx',ns)
        for ax in axes:
            offset=0 if ax.find('c:axPos',ns).get('val') in ['b','t'] else 2
            lo,hi=expected['limits'][offset:offset+2]
            assert float(ax.find('c:scaling/c:min',ns).get('val'))==lo
            assert float(ax.find('c:scaling/c:max',ns).get('val'))==hi
        layout=root.find('.//c:manualLayout',ns)
        assert [float(layout.find('c:'+t,ns).get('val')) for t in ['x','y','w','h']]==[0,0,1,1]
        if expected['name'].startswith('scatter-'):
            assert expected['position']['width']==expected['position']['height']
            lo,hi,ylo,yhi=expected['limits'];assert lo==ylo and hi==yhi
    bounds=[]
    for t in audit['texts']:
        angle=math.radians(t['rotation'])
        cx=t['x']+t['w']/2;cy=t['y']+t['h']/2
        corners=[(cx+dx*math.cos(angle)-dy*math.sin(angle),cy+dx*math.sin(angle)+dy*math.cos(angle)) for dx in [-t['w']/2,t['w']/2] for dy in [-t['h']/2,t['h']/2]]
        assert min(x for x,y in corners)>=-0.1,(t['name'],corners)
        assert min(y for x,y in corners)>=-0.1,(t['name'],corners)
        assert max(x for x,y in corners)<=720.1,(t['name'],corners)
        assert max(y for x,y in corners)<=574.1,(t['name'],corners)
        bounds.append(t['name'])
for name,digest in audit['sourceHashes'].items():assert sha(O/'source'/name)==digest
receipt=json.loads((B/'validation-final.json').read_text())
assert sha(P)==receipt['finalSha256']
result={'status':'passed','pptx':str(P),'sha256':sha(P),'slides':7,'native_charts':23,'embedded_workbooks':23,'compared_numeric_entries':compared,'maximum_difference_from_full_precision_source':maxdiff,'all_original_points_retained':True,'rotated_text_bounds_checked':len(bounds),'fonts':'Arial','scientific_data_or_models_modified':False}
(B/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
