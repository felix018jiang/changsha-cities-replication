"""Test priority for named communities against the original municipal comparison.
Run as python -B code/test_priority.py /path/to/S2 /separate/output.
"""
from pathlib import Path
import sys,hashlib,itertools,time
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
HERE=Path(__file__).resolve().parents[1]
S2=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(S2/'code'))
from check_portable import verify
from rural_first import solution
out=Path(sys.argv[2])
out.mkdir(exist_ok=True,parents=True)
def write(df,stem):
 df.to_csv(out/(stem+'.csv'),index=False,float_format='%.12g')
def masks(city):
 places=pd.read_csv(HERE/'data/places.csv')
 f=places[places.city==city]
 m=f.merge(pd.read_csv(HERE/'data/matches.csv'))
 ok=m.group_ok.eq(1);exact=m.name.eq(1);wide=exact|m.address.eq(1)
 panels={'Scoped':ok&exact,'Address':ok&wide,'Variant':ok&(wide|m.alias.eq(1)),'Unscoped':exact}
 excluded=m.loc[exact&~ok,'code'].unique()
 for key in excluded:
  panels[key]=(ok|m.code.eq(key))&exact
 outm={'Base':set()};acc=[]
 for scheme,include in panels.items():
  d=m[include]
  a=d[d.site>=0]
  ids=set(a.site);outm[scheme]=ids
  acc.append(dict(city=city,scheme=scheme,names=len(f),directory=d.code.nunique(),records=d.record.nunique(),
                  located=a.code.nunique(),sites=len(ids),missed=' '.join(sorted(set(f.code)-set(a.code))),positions=encode(ids)))
 assert outm['Address']==outm['Scoped']
 return outm,acc
def encode(sets):return ' '.join(map(str,sorted(sets)))
def tag(sets):return hashlib.sha256(encode(sets).encode()).hexdigest()
def evaluate(city):
 masks0,cross=masks(city)
 losses=pd.read_csv(S2/'results'/(city+'_transfer_losses.csv')).set_index(['rep','standard','menu'])
 J=load_npz(S2/'data/profiles'/(city+'_rural_air.npz')).astype(float)
 results=[];start=time.monotonic()
 def step(i,lists,A,weights,den,t,B,from_set,attained):
  pool=sorted(int(x) for x in lists['O'])
  Q=len(lists['D']);best=t.total_required
  raw=J.T@weights
  bycity=raw[:,-3:].sum(1)
  allorder=sorted(pool,key=lambda j:(-bycity[j],j))
  idx=range(len(den)-3)
  byarea=[sorted([j for j in pool if raw[j,g]>0],key=lambda j:(-raw[j,g],j)) for g in idx]
  def pick(rule,keep):
   take=set(keep)
   if rule=='N':
    a,b=divmod(Q-len(take),len(idx))
    for g in idx:
     take.update([x for x in byarea[g] if x not in keep][:a+int(g<b)])
   for x in allorder:
    if len(take)>=Q:break
    take.add(x)
   assert len(take)==Q and take<=lists['O']
   if not keep:assert take==lists[rule]
   return take
  W=np.c_[weights[:,:-2],weights[:,-3:].sum(1)]
  empty=np.empty((A.shape[1],0),bool)
  cases={'Common':(.20,True)}
  if t.rate_required>1.e-7:
   cases.update({'Local':(t.rate_required,True),'District':(t.rate_required,False)})
  cache={}
  for rule in ('D','N'):
   for name,matched in masks0.items():
    keep=matched&lists['O']
    current=pick(rule,keep)
    code=tag(current)
    for target,(rate,rural) in cases.items():
     goal=np.r_[den[:-2]*rate/100,best];goal[-2]*=rural
     key=(target,code)
     if key not in cache:
      seen=(A[:,sorted(current)].getnnz(axis=1)>0)
      gap=W[seen].sum(0)-goal
      failure='District' if min(gap[:-2])<-2.e-5 else 'Rural' if gap[-2]<-2.e-5 else 'Total' if gap[-1]<-2.e-5 else 'Budget'
      witness=solution(A,current,W,goal,empty,B) if failure=='Budget' else None
      passed=witness is not None
      cache[key]=(passed,'Met' if passed else failure,encode(witness) if passed else '')
     passed,reason,sites=cache[key]
     if target!='Common':
      standard='rural_half' if rural else 'district_half'
      if name=='Base':assert passed==losses.loc[i,standard,rule].initial
      assert not passed or losses.loc[i,standard,'O'].initial
     results.append(dict(city=city,rep=i,target=target,menu=rule,scheme=name,
       reserved=len(keep),new=len(current-lists[rule]),reviews=Q,openings=B,volume=best,percent=rate,
       signature=code,passed=int(passed),reason=reason,selection=sites))
  if i%25==0:print(city,i,len(results),round(time.monotonic()-start,1),flush=True)
 verify(city,'rural',callback=step)
 f=pd.DataFrame(results);ref=f[f.scheme=='Base'].set_index(['rep','target','menu']).passed
 f=f.join(ref.rename('base'),on=['rep','target','menu'])
 f['won']=((f.passed==1)&(f.base==0)).astype(int);f['lost']=((f.passed==0)&(f.base==1)).astype(int)
 f['changed']=f.new.gt(0).astype(int)
 outstats=f.groupby(['city','target','menu','scheme'],sort=False).agg(n=('rep','size'),base=('base','sum'),
  passed=('passed','sum'),won=('won','sum'),lost=('lost','sum'),changed=('changed','sum'),reserve=('reserved','median'),changes=('new','median')).reset_index()
 check=pd.read_csv(S2/'results'/(city+'_absolute_levels.csv'))
 for rule in ['D','N']:
  assert outstats.query("target=='Common' and menu==@rule and scheme=='Base'").passed.item()==check.query("level==2 and menu==@rule").permitted.item()
 assert (outstats.passed==outstats.base+outstats.won-outstats.lost).all()
 write(f,city+'_cases');write(outstats,city+'_counts')
 print(outstats[outstats.target=='Local'].to_string(index=False),flush=True)
 return cross
if __name__=='__main__':
 rs=[]
 for city in ['Wuhan','Changsha']:rs.extend(evaluate(city))
 write(pd.DataFrame(rs),'links')

