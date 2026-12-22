"""Independent audit of every replayed choice. Arguments are S2, results and diagnostics."""
from pathlib import Path
from collections import Counter
import sys,hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
study=Path(__file__).resolve().parents[1]
parent,source,audit=map(Path,sys.argv[1:])
sys.path.insert(0,str(parent/'code'))
from independent_bound import one
audit.mkdir(exist_ok=True,parents=True)
def encode(value):return ' '.join(map(str,sorted(value)))
def decode(value):
 if not isinstance(value,str):assert pd.isna(value);return set()
 a=value.split()
 assert len(a)==len(set(a))
 return set(map(int,a))
def read(p):return pd.read_csv(p,keep_default_na=False)
def build(city):
 a=read(study/'data/places.csv');a=a[a.city==city]
 h=read(study/'data/matches.csv')
 book=a.set_index('code')
 labels=[]
 assert len(a)==a.code.nunique()==(37 if city=='Wuhan' else 18)
 for row in h.itertuples():
  if row.code not in book.index:continue
  allow=book.at[row.code,'directory_groups'].split('|')
  assert bool(row.group_ok)==(row.directory_group in allow)
  labels.append(row)
 versions={y.scheme:y for y in read(source/'links.csv').itertuples() if y.city==city};options={'Base':set()}
 wrong={'W19','W30'} if city=='Wuhan' else {'C14'}
 assert {v.code for v in labels if not v.group_ok}==wrong
 assert set(versions)==wrong|{'Scoped','Unscoped','Address','Variant'}
 for k,q in versions.items():
  accepted=[]
  for v in labels:
   if not v.group_ok and k not in ('Unscoped',v.code):continue
   if v.name or (k in ('Address','Variant') and v.address) or (k=='Variant' and v.alias):accepted.append(v)
  hit=[v for v in accepted if v.site!=-1]
  places={v.site for v in hit}
  assert places==decode(q.positions) and len(places)==q.sites
  assert len({v.code for v in hit})==q.located and len({v.code for v in accepted})==q.directory
  assert len({v.record for v in accepted})==q.records
  assert set(a.code)-{v.code for v in hit}==set(q.missed.split())
  options[k]=places
 if city=='Wuhan':
  linked=read(parent/'data/linked_locations.csv')
  assert options['W30']-options['Scoped']=={int(linked.loc[linked.record=='WH04','location'].item())}=={531}
 return options
def audit_city(city,code):
 opts=build(city)
 stem=city+'_rural'
 ref=read(parent/'results'/(stem+'_siting.csv')).set_index(['rep','menu'])
 paths=parent/'data/profiles'
 with np.load(paths/(stem+'.npz')) as z:
  area=z['district'];mass=z['mass']
 cover=load_npz(paths/(stem+'_cover.npz')).astype(float)
 air=load_npz(paths/(stem+'_air.npz')).astype(float)
 partitions=sorted(set(area))
 by=[np.where(area==i)[0] for i in partitions]
 unpaired=[j for j,g in enumerate(by) if g.size%2]
 rng=np.random.default_rng(20261217+code)
 d=read(source/(city+'_cases.csv'))
 assert not d.duplicated(['rep','menu','scheme','target']).any()
 count=Counter();stats=[];changes=[];traces=[]
 for rep in range(1,201):
  e=rng.permutation(unpaired)[:(len(unpaired)+1)//2]
  cand=np.sort(np.concatenate([rng.choice(v,v.size//2+int(j in e),replace=False) for j,v in enumerate(by)]))
  offer=set(cand)
  row=ref.loc[rep,'O']
  assert offer==decode(row.list_code)
  reviews=int(len(cand)*155/284+.5);K=int(len(cand)*46/284+.5)
  L=mass.copy();L[cover[:,np.setdiff1d(np.arange(len(area)),cand)].getnnz(axis=1)>0]=0
  W=np.column_stack([L[:,:-2],L[:,-3:].sum(axis=1)])
  nearby=air[:,cand].T@L
  pooled=np.argsort(-nearby[:,-3:].sum(axis=1),kind='stable')
  city_order=cand[pooled]
  T=float(row.total_at_open_max)*.90
  r=float(row.rate_at_open_maximin)/200
  assert abs(T-row.total_required)<2e-5
  goals={'Common':(0.002,True)}
  if r>1e-9:goals.update(District=(r,False),Local=(r,True))
  visits=d[d.rep==rep]
  assert len(visits)==len(goals)*2*len(opts)
  plans={};cache={};exposed={}
  for rule in ['D','N']:
   for version,points in opts.items():
    reserve=offer.intersection(points)
    selected=reserve.copy()
    if rule=='N':
     numbers=np.bincount(np.arange(reviews-len(reserve))%len(partitions),minlength=len(partitions))
     for j,num in enumerate(numbers):
      z=nearby[:,j]
      sequence=cand[np.argsort(-z,kind='stable')]
      positive=set(cand[z>0])
      eligible=[v for v in sequence if v in positive and v not in reserve]
      selected|=set(eligible[:num])
    others=[v for v in city_order if v not in selected]
    selected|=set(others[:reviews-len(selected)])
    if version=='Base':assert selected==decode(ref.loc[rep,rule].list_code)
    assert len(selected)==reviews and reserve<=selected<=offer
    plans[rule,version]=selected
    exposed[rule,version]=reserve
  marked={}
  for v in visits.itertuples():
   key=(v.menu,v.scheme);chosen=plans[key]
   assert v.signature==hashlib.sha256(encode(chosen).encode()).hexdigest()
   assert v.new==len(chosen-plans[v.menu,'Base']) and v.reserved==len(exposed[key])
   assert v.reviews==reviews and v.openings==K
   assert abs(v.volume-T)<2.e-5
   rate,rural=goals[v.target]
   assert abs(v.percent/100-rate)<1.e-9
   goal=W.sum(0)*rate;goal[-1]=T
   if not rural:goal[-2]=0
   names=decode(v.selection)
   assert v.passed==int(bool(names))
   if names:
    assert len(names)<=K and names<=chosen
    gain=W[cover[:,sorted(names)].getnnz(axis=1)>0].sum(0)
    assert (gain+2.e-5>=goal).all()
    cert='Witness'
   else:
    pos=(v.target,v.signature)
    if pos not in cache:cache[pos]=one(cover,chosen,W,goal,K)[0]
    cert=cache[pos]
   count[cert]+=1
   available=W[cover[:,sorted(chosen)].getnnz(axis=1)>0].sum(0)
   deficit=available-goal
   reason='Met' if v.passed else 'District' if min(deficit[:-2])<-2.e-5 else 'Rural' if deficit[-2]<-2.e-5 else 'Total' if deficit[-1]<-2.e-5 else 'Budget'
   assert v.reason==reason
   marked[v.menu,v.scheme,v.target]=(v,available,goal,names)
  for (rule,version,goalkey),(v,gain,goal,names) in marked.items():
   b=marked[rule,'Base',goalkey][0]
   assert v.base==b.passed and v.won-v.lost==v.passed-b.passed and v.won*v.lost==0
   x,a,_,n0=marked[rule,'Scoped',goalkey]
   diff=v.passed-x.passed
   if not diff:continue
   keep=plans[rule,version];plain=plans[rule,'Scoped']
   changes.append(dict(city=city,rep=rep,target=goalkey,menu=rule,alternative=version,scoped=x.passed,
       alternate=v.passed,from_reason=x.reason,to_reason=v.reason,dropped=encode(plain-keep),added=encode(keep-plain),
       witness_lost=encode(n0-keep),witness_added=encode(names-plain),
       rural_scope=a[-2],rural_alternative=gain[-2],rural_required=goal[-2],total_required=goal[-1]))
   for loc in sorted(keep^plain):
    indiv=W[cover[:,loc].nonzero()[0]].sum(0)
    traces.append(dict(city=city,rep=rep,target=goalkey,menu=rule,alternative=version,
          site=loc,in_scoped=int(loc in plain),in_reserve=int(loc in exposed[rule,version]),
          in_witness=int(loc in names|n0),district=area[loc],total=indiv[-1],rural=indiv[-2]))
  if rep%50==0:print('Certified',city,rep,sum(count.values()),flush=True)
 stats=read(source/(city+'_counts.csv'))
 for w in stats.itertuples():
  part=d[(d.target==w.target)&(d.menu==w.menu)&(d.scheme==w.scheme)]
  assert len(part)==w.n
  for field in ['base','passed','won','lost','changed']:assert part[field].sum()==getattr(w,field)
  assert part.reserved.median()==w.reserve and part.new.median()==w.changes
 assert len(d)==stats.n.sum()==sum(count.values())
 return changes,traces,[dict(city=city,method=k,rows=v) for k,v in count.items()]
if __name__=='__main__':
 output=[[],[],[]]
 for city,code in [('Wuhan',420100),('Changsha',430100)]:
  for collection,values in zip(output,audit_city(city,code)):collection.extend(values)
 for label,items in zip(('switches','site_differences','checks'),output):
  pd.DataFrame(items).to_csv(audit/(label+'.csv'),index=False,float_format='%.12g')
 print(pd.DataFrame(output[-1]).to_string(index=False))
