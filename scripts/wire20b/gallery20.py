"""RTX views generated strictly from integrated states."""
from base20 import *
def detail(app,f):
    from render20 import capture
    capture(app,f,views=['detail'],begin=530,end=694)
def main(app,f):
    from render20 import capture
    capture(app,f,views=['profile','wide','wrist','top','cable'])
    detail(app,f)
def more(app,root):
    from scene20 import export
    from render20 import capture
    from probe20 import render_probes
    render_probes(root,app)
    for tag in ['soft','stiff','skip','open','pass','raw','state']:
        export(root/tag)
        capture(app,root/tag,views=['cable']if tag in ('soft','stiff','skip')else ['profile'])
    for tag in ['turn_test','withdraw']:
        export(root/tag)
        detail(app,root/tag)
    export(root/'home')
    capture(app,root/'home',views=['wide','cable'],begin=663)
