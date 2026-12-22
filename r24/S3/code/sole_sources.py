"""Verify the municipal denominator from the original paths and population grids, if available.
Use a working copy of S3 and pass the local parent of data. No original paths are distributed.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import sys,hashlib
root=Path(__file__).resolve().parents[1]
direct=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent
arch=root/('full' if (root/'full').is_dir() else 'results')
base=pd.read_csv(arch/'sole_sites.csv')
log=[];special=[]
for city,v in base.groupby('city'):
 source={}
 for key,fields in {'paths':['i','j','walk','provider_link'],'smod':['land'],'age':['weight']}.items():
  f=direct/'data'/f'{city}_{key}.npz'
  with np.load(f,allow_pickle=False) as z:
   for field in fields:source[field]=z[field]
  with f.open('rb') as a:h=hashlib.file_digest(a,'sha256').hexdigest()
  log.append([city,key,h])
 i,j,d,land,w=[source[k] for k in ['i','j','walk','land','weight']]
 good=d<=720.
 assert len(w)==len(land) and len(v)==len(source['provider_link'])
 # Keep one pair per mapped origin and location before counting alternatives.
 pairs=np.unique(i[good].astype('int64')*len(v)+j[good])
 rows,cols=divmod(pairs,len(v))
 only=np.bincount(rows,minlength=len(w))[rows]==1
 rows=rows[only];cols=cols[only]
 assert len(np.unique(rows))==len(rows)
 cat=land[rows]
 assert np.isin(cat,[10,11,12,13,21,22,23,30]).all(),np.unique(cat)
 for site in np.unique(cols[cat==10]):
  m=(cat==10)&(cols==site);special.append([city,int(site),int(m.sum()),w[rows[m]].sum()])
 for name,s in [('alone',np.ones(len(cat),bool)),('rural',np.isin(cat,[11,12,13])),
                 ('urban',cat==30),('middle',~np.isin(cat,[11,12,13,30]))]:
  by=np.bincount(cols[s],weights=w[rows[s]],minlength=len(v))
  field='town' if name=='middle' and 'middle' not in v.columns else name
  np.testing.assert_allclose(by,v.sort_values('site')[field].to_numpy(),rtol=1e-10,atol=2.e-6)
 print(city,'unique origins counted once',len(rows),np.unique(cat),'max residual',max(abs(by-v.sort_values('site')[field].values)))
small=pd.DataFrame(special,columns=['city','site','origins','water'])
key=root/'data/sole_water.csv'
if key.exists():pd.testing.assert_frame_equal(small,pd.read_csv(key))
else:small.to_csv(key,index=False)
new=pd.DataFrame(log,columns=['city','source','sha256'])
dest=root/'data/sole_inputs.csv'
if dest.exists():pd.testing.assert_frame_equal(new,pd.read_csv(dest))
else:new.to_csv(dest,index=False)
