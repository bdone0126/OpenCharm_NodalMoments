"""Shared helpers. All inputs are local to this supplement."""
import json,os,csv,hashlib
from pathlib import Path
assert __debug__, 'Run without -O'
os.chdir(Path(__file__).resolve().parent)
conf=json.loads(Path('checks.json').read_text())
def read(p):
 with Path(p).open() as h:return list(csv.DictReader(h))
def old(n,s):return read('data/'+s+'.csv')
def table(k,a):
 rows=read('data/check_'+k+'.csv')
 assert len(rows)==len(a)
 for before,now in zip(rows,a):
  for field,x in now.items():
   y=before[field]
   if isinstance(x,float):
    assert abs(float(y)-x)<max(1e-15,abs(x)*1e-10),(field,x,y)
   else: assert y==str(x),(field,x,y)
 print(k,len(a),'rows checked')
