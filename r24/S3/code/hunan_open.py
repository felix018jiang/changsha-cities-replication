"""Can the two corroborated sites open while meeting all the requirements?
Compare original district nomination, walking scores and open review with fixed targets.
"""
from pathlib import Path
import sys,time
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
s2,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(s2/'code'))
from rural_first import solution
home=Path(__file__).resolve().parents[1]
def encode(a):return ' '.join(map(str,sorted(a)))
def get(city,kind):
 t=pd.read_csv(s2/'results'/f'{city}_{kind}_siting.csv')
 return t.set_index(['rep','menu'])
def parse(x):return set(map(int,x.split()))
def calc(p):
 t0=time.monotonic()
 city=p.city;j=p.site
 raw=get(city,'rural');road=get(city,'ruralroadscore')
 src=s2/'data'/'profiles'
 with np.load(src/(city+'_rural.npz')) as z:
  X=z['mass'];n=len(z['district'])
 a=load_npz(src/(city+'_rural_cover.npz')).astype(np.int32).tocsr()
 f=np.zeros((n,1),bool);f[j,0]=True
 rows=[]
 for i in range(1,201):
  b=raw.loc[i,'O'];all_c=parse(b.list_code)
  if j not in all_c:continue
  base=np.ones(n,int);base[sorted(all_c)]=0
  w=X*((a@base)==0)[:,None]
  W=np.c_[w[:,:-2],w[:,-3:].sum(1)]
  B=int(b.openings)
  assert W[a[:,j].toarray().ravel()>0,-1].sum()>0
  Q=int(raw.loc[(i,'N'),'n_reviewed'])
  assert Q>B
  assert all_c==parse(road.loc[(i,'O'),'list_code'])
  targets={'Common':(.2,True)}
  if b.positive_floor:
   targets.update(District=(b.rate_required,False),Local=(b.rate_required,True))
  for menu,pool in [('N',parse(raw.at[(i,'N'),'list_code'])),('Walk',parse(road.at[(i,'N'),'list_code'])),('O',all_c)]:
   assert pool<=all_c and (menu=='O' or len(pool)==Q)
   for target,(r,rural) in targets.items():
    goal=W.sum(0)*r/100.;goal[-1]=b.total_required
    if not rural:goal[-2]=0
    h=dict(city=city,site=j,rep=i,menu=menu,target=target,listed=int(j in pool),reviews=len(pool),openings=B,percent=r,total=b.total_required)
    for with_site,name in enumerate(['exclude','include']):
     choices=pool|{j} if with_site else pool-{j}
     plan=solution(a,choices,W,goal,f if with_site else f[:,:0],B)
     success=int(plan is not None)
     h[name]=success;h['selection_'+name]=encode(plan) if success else ''
     if success:
      assert (j in set(plan))==bool(with_site)
      if j not in pool and with_site:assert pool-set(plan)
    h['available']=int(h['include'] and h['listed'])
    h['original']=int(h['available'] or h['exclude'])
    h['one_exchange']=int(h['include'] and not h['listed'])
    rows.append(h)
  if i%25==0:print(city,i,len(rows),round(time.monotonic()-t0,1),flush=True)
 return rows
links=pd.read_csv(home/'data/hunan_links.csv').query('role=="Main"')
assert len(links)==2
x=pd.DataFrame([row for p in links.itertuples() for row in calc(p)])
x.to_csv(out/'hunan_plans.csv',index=False,float_format='%.12g')
print('Screened',len(x),'site and target combinations')

