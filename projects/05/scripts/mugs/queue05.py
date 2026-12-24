from trials import *
import copy
base=load(ROOT/'prior/demo.json')
def prev(name):return copy.deepcopy(base if name=='original' else version(name))
def trial(tag,pred,items,last=740,**kwargs):
    submit(tag,pred,[[key,last,recipe]for key,recipe in items],**kwargs)
def move(b,seq,j=0):
    return b+[dict(arm=j,translate=seq)]
