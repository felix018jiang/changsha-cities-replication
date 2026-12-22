"""Compare district cycles using independently drawn city profiles and coverage certificates."""
from pathlib import Path
from collections import Counter
import sys,hashlib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
root,replay,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(root/'code'))
from independent_bound import one
from verify_priority import build,encode,decode,read
out.mkdir(parents=True,exist_ok=True)
def audit(city,target):
 options=build(city)
 policy=['Scoped','Unscoped']
 status=Counter()
 d=read(replay/(city+'_rotation.csv'))
 d=d[d.target==target]
 label=city+'_rural';pro=root/'data/profiles'
 refs=read(root/'results'/(label+'_siting.csv')).set_index(['rep','menu'])
 with np.load(pro/(label+'.npz')) as data:
  area=data['district'];mass=data['mass']
 w=load_npz(pro/(label+'_cover.npz'))
 j=load_npz(pro/(label+'_air.npz')).astype(float)
 areas=sorted(set(area));g=len(areas)
 assert g==(13 if city=='Wuhan' else 9)
 assert not d.duplicated(['rep','offset','mode','version']).any()
 assert set(d.target)=={target}
 verify0=read(replay/(city+'_cases.csv'))
 verify0=verify0[(verify0.target==d.target.iloc[0])&(verify0.menu=='N')].set_index(['rep','scheme'])
 assert set(verify0.index.get_level_values(0))==set(d.rep)
 collect=[];deltas=[]
 for rep,v in d.groupby('rep'):
  assert len(v)==g*5
  rr=refs.loc[rep,'O']
  pool=decode(rr.list_code);h=np.zeros(len(area),bool);h[sorted(pool)]=True
  Q=int(refs.loc[rep,'N'].n_reviewed);k=int(rr.openings)
  active=w[:,~h].getnnz(axis=1)==0
  weights=mass*active[:,None];groups=np.c_[weights[:,:-2],weights[:,-3:].sum(axis=1)]
  level=rr.rate_at_open_maximin/200 if target!='Common' else .002
  required=np.r_[groups[:,:-1].sum(0)*level,.90*rr.total_at_open_max]
  if target=='District':required[-2]=0
  priority=j.T@weights;total=priority[:,-3:].sum(1)
  yes=np.where(h)[0];ranking=yes[np.argsort(-total[yes],kind='stable')]
  place={s:i for i,s in enumerate(ranking)}
  district=np.argsort(-priority[yes,:g],kind='stable',axis=0)
  lists={};cache={};cached={}
  for mode,version in [('Original','Base'),('Reallocate','Scoped'),('Reallocate','Unscoped'),('Keep','Scoped'),('Keep','Unscoped')]:
   lock=options[version]&pool
   protected=lock if mode=='Reallocate' else set()
   seq=[]
   for a in range(g):
    seq.append([i for i in yes[district[:,a]] if priority[i,a]>0 and i not in protected])
   rows=v[(v['mode']==mode)&(v.version==version)].set_index('offset')
   assert set(rows.index)==set(range(g))
   for shift in range(g):
    obs=rows.loc[shift]
    slots=[0]*g
    promoted=set()
    for ix in range(Q-len(protected)):
     areaid=(shift+ix)%g
     here=seq[areaid]
     if slots[areaid]<len(here):promoted.add(here[slots[areaid]])
     slots[areaid]+=1
    assert list(map(int,obs.quota.split()))==slots
    starting=promoted|protected
    fill=[ix for ix in ranking if ix not in starting]
    nominations=starting|set(fill[:Q-len(starting)])
    if mode=='Original':
     base=nominations
     if shift==0:assert base==decode(refs.loc[rep,'N'].list_code)
    else:base=lists[shift,'Original','Base'][0]
    core=lists[shift,'Original','Base'][1] if mode!='Original' else promoted
    if mode=='Keep':
     assert nominations==base
     chosen=sorted(nominations|lock,key=lambda s:(s not in lock,s not in core,place[s]))[:Q]
     nominations=set(chosen)
    assert lock<=nominations and len(nominations)==Q
    assert decode(obs.reserve)==lock and decode(obs.originally_listed)==lock&base
    assert decode(obs.promoted)==lock-base
    assert decode(obs.moved)==nominations-base and decode(obs.removed)==base-nominations
    assert obs.dropped_nominees==len(core-nominations)
    assert obs.signature==hashlib.sha256(encode(nominations).encode()).hexdigest()
    if shift==0 and mode!='Keep':
     intro=verify0.loc[rep,version]
     assert obs.signature==intro.signature and obs.success==intro.passed
    proof=decode(obs.selection)
    assert len(proof)<=k and proof<=nominations and int(bool(proof))==obs.success
    if proof:
     upper=groups[w[:,sorted(proof)].getnnz(axis=1)>0].sum(0)
     assert (upper+2.e-5>=required).all()
     method='Witness'
    else:
     if obs.signature not in cache:cache[obs.signature]=one(w,nominations,groups,required,k)[0]
     method=cache[obs.signature]
    status[method]+=1
    lists[shift,mode,version]=(nominations,promoted,obs.success,lock)
  for i in range(g):
   original=lists[i,'Original','Base']
   for strategy in ['Reallocate','Keep']:
    aa=lists[i,strategy,'Scoped'];bb=lists[i,strategy,'Unscoped']
    extra=bb[3]-aa[3]
    collect.append(dict(city=city,target=target,offset=i,mode=strategy,partitions=1,base=original[2],scoped=aa[2],gained=int(aa[2]>original[2]),
      lost=int(aa[2]<original[2]),unscoped=bb[2],added=int(bb[2]>aa[2]),removed=int(bb[2]<aa[2]),switches=int(aa[2]!=bb[2]),
      displaced=int(bool(original[1]-aa[0]))))
    deltas.append(dict(city=city,target=target,rep=rep,offset=i,mode=strategy,retained_priorities_only=int(extra<=aa[0]),
      wrong_eligible=len(extra),wrong_in_scoped=len(extra&aa[0]),different_sites=len(bb[0]-aa[0]),
      replaces_extra=int(bool((bb[0]-aa[0])&extra)),change=bb[2]-aa[2],
      listed_before=encode(extra&aa[0]),dropped=encode(aa[0]-bb[0]),added=encode(bb[0]-aa[0])))
  if rep%50==0:print('Checked',city,target,rep,sum(status.values()),flush=True)
 assert sum(status.values())==len(d)
 return collect,deltas,[dict(city=city,target=target,method=k,rows=v) for k,v in status.items()]
if __name__=='__main__':
 a=[];h=[];v=[]
 for c in ['Wuhan','Changsha']:
  for target in ['Local','Common','District']:
   q,r,s=audit(c,target);a.extend(q);h.extend(r);v.extend(s)
 keys=['city','target','offset','mode']
 xx=pd.DataFrame(a).groupby(keys).sum().sort_index()
 yy=read(replay/'rotation_counts.csv').set_index(keys).sort_index()
 pd.testing.assert_frame_equal(xx,yy)
 pd.DataFrame(h).to_csv(out/'rotation_differences.csv',index=False)
 pd.DataFrame(v).to_csv(out/'rotation_checks.csv',index=False)
 print(pd.DataFrame(v).to_string(index=False))
