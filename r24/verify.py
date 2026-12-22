"""Check the research archive with the Python standard library, then optionally replay the displays."""
import sys,subprocess,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
if not __debug__:raise ValueError('Assertions must be enabled')
def check():
 sums={l[66:]:l[:64] for l in (base/'SHA256SUMS.txt').read_text().splitlines()}
 for key,digest in sums.items():
  p=base/key
  assert p.resolve().is_relative_to(base)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,key
 print('Verified',len(sums),'checksums')
 subprocess.run([sys.executable,'-I','-S','-B',str(base/'S2/code/check_institutional.py')],check=True)
 if '--tables' in sys.argv:
  import json
  from evidence import F,fmt,expand
  import tables
  for k,(x,src) in json.loads((base/'displays.json').read_text()).items():
   assert F[k][0]==x and F[k][1]==src,k
  for k,rows in [('main',tables.M),('supplement',tables.S)]:
   assert expand(json.dumps(rows,ensure_ascii=False))==(base/(k+'.json')).read_text()
  print('Recomputed article and supplement tables and',len(F),'source measures')
if __name__=='__main__':check()
