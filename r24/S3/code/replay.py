"""Confirm archive contents. Rebuild study from supplied grouped municipal data on request."""
import argparse,hashlib,subprocess,sys,tempfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('S2',nargs='?',type=Path)
p.add_argument('--rebuild',action='store_true')
args=p.parse_args()
study=Path(__file__).resolve().parents[1]
def checks(folder):
 files=(folder/'SHA256SUMS.txt').read_text().splitlines()
 for row in files:
  assert not Path(row[66:]).is_absolute() and '..' not in Path(row[66:]).parts
  assert hashlib.sha256((folder/row[66:]).read_bytes()).hexdigest()==row[:64],row
 print('SHA-256',folder.name,len(files),'files',flush=True)
if not __debug__:raise RuntimeError('Run with Python assertions enabled')
checks(study)
if args.S2 is None:
 if args.rebuild:raise ValueError('Supply the directory S2 to rebuild')
 sys.exit()
parent=args.S2.resolve()
checks(parent)
import pandas as pd
def call(name,*paths):
 print('Checking',name,flush=True)
 subprocess.run([sys.executable,'-B',str(study/'code'/(name+'.py')),*map(str,paths)],check=True)
def comparison(out):
 expected=study/'results'
 old_files={x.name for x in expected.glob('*.csv')}
 assert old_files=={x.name for x in out.glob('*.csv')}
 for name in sorted(old_files):
  a=pd.read_csv(expected/name,dtype={'selection':str,'maximizer':str})
  b=pd.read_csv(out/name,dtype={'selection':str,'maximizer':str})
  assert a.shape==b.shape and list(a)==list(b),name
  # Different solvers can choose different maximisers or use different certificates.
  # Each is verified before comparison.
  excluded={'selection','maximizer','upper_check','witness_lost','witness_added','in_witness','selection_include','selection_exclude'}
  if name=='hunan_certificates.csv':
   key=['city','target','condition']
   a=a.groupby(key).rows.sum().reset_index()
   b=b.groupby(key).rows.sum().reset_index()
  if name in ('checks.csv','rotation_checks.csv'):
   idx=[i for i in ['city','target'] if i in a]
   a=a.groupby(idx).rows.sum().reset_index()
   b=b.groupby(idx).rows.sum().reset_index()
  cols=[field for field in a if field not in excluded]
  pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=False,atol=2.e-5,rtol=1.e-10,check_dtype=False,obj=name)
 print('Compared',len(old_files),'tables',flush=True)
with tempfile.TemporaryDirectory() as folder:
 fresh=Path(folder)
 original=study/'results'
 observed=fresh if args.rebuild else original
 if args.rebuild:
  call('test_priority',parent,fresh)
  call('rotations',parent,fresh)
 call('hunan',parent,fresh)
 call('sole_options',parent,fresh,fresh)
 call('sole_denominators',parent,fresh)
 if args.rebuild:call('hunan_open',parent,fresh)
 call('hunan_verify',parent,observed,fresh)
 call('verify_priority',parent,observed,fresh)
 call('verify_rotations',parent,observed,fresh)
 call('pivotal_sites',parent,observed,fresh)
 if not args.rebuild:
  for name in original.glob('*.csv'):
   if not (fresh/name.name).exists() and name.stem not in ['margins','rotation_summary','notice_overlap']:
    (fresh/name.name).write_bytes(name.read_bytes())
 call('tabulate',parent,fresh)
 comparison(fresh)
 print('Validated all community, screening and opening comparisons.',flush=True)
