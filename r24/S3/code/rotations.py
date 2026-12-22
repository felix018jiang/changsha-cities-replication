"""Rotate the first district receiving a remainder place and protect existing nominees."""
from pathlib import Path
import sys,hashlib,time
import pandas as pd,numpy as np
from scipy.sparse import load_npz
base=Path(__file__).resolve().parents[1];p,output=map(Path,sys.argv[1:])
sys.path.insert(0,str(p/'code'))
from check_portable import verify
from rural_first import solution
def encode(ids):return ' '.join(map(str,sorted(ids)))
def hid(ids):return hashlib.sha256(encode(ids).encode()).hexdigest()
def replay(city,target):
 raw=city+'_rural';start=time.monotonic()
 J=load_npz(p/'data/profiles'/(raw+'_air.npz')).astype(float)
 links=pd.read_csv(output/'links.csv').query('city==@city')
 first=pd.read_csv(output/(city+'_cases.csv')).query("target==@target and menu=='N'").set_index(['rep','scheme'])
 priorities={k:set(map(int,links[links.scheme==k].positions.item().split())) for k in ['Scoped','Unscoped']}
 lines=[]
 def experiment(rep,choices,A,mass,den,t,B,measure,check):
  if target!='Common' and not t.positive_floor:return
  sites=choices['O'];n=len(den)-3;reviews=len(choices['N'])
  w=np.c_[mass[:,:-2],mass[:,-3:].sum(1)]
  requirements=np.r_[den[:-2]*(.002 if target=='Common' else t.rate_required/100),t.total_required]
  if target=='District':requirements[-2]=0.
  scores=J.T@mass;cityscore=scores[:,-3:].sum(1)
  ordered=sorted(sites,key=lambda j:(-cityscore[j],j))
  district=[sorted((s for s in sites if scores[s,i]>0),key=lambda j:(-scores[j,i],j)) for i in range(n)]
  def allot(reserve,start):
   alloc=np.full(n,(reviews-len(reserve))//n)
   alloc[(start+np.arange((reviews-len(reserve))%n))%n]+=1
   nominees=set()
   for ix,seq in enumerate(district):nominees.update([z for z in seq if z not in reserve][:alloc[ix]])
   take=set(reserve)|nominees
   take.update([z for z in ordered if z not in take][:reviews-len(take)])
   assert len(take)==reviews
   return take,nominees,alloc
  cache={}
  for t0 in range(n):
   initial,nom,q=allot(set(),t0)
   if t0==0:assert initial==choices['N']
   def run(mode,key,chosen,reserved,allocation,cut):
    token=hid(chosen)
    if token not in cache:
     plan=solution(A,chosen,w,requirements,np.zeros((A.shape[1],0),dtype=bool),B)
     cache[token]=(int(plan is not None),encode(plan) if plan is not None else '')
    hit,opening=cache[token]
    if t0==0 and mode!='Keep':
     z=first.loc[rep,key]
     assert token==z.signature and hit==z.passed
    lines.append(dict(city=city,rep=rep,offset=t0,target=target,mode=mode,version=key,quota=' '.join(map(str,allocation)),
     reserve=encode(reserved),originally_listed=encode(initial&reserved),promoted=encode(reserved-initial),moved=encode(chosen-initial),removed=encode(initial-chosen),
     dropped_nominees=cut,signature=token,success=hit,selection=opening))
   run('Original','Base',initial,set(),q,0)
   for key,points in priorities.items():
    selected=points&sites
    post,remaining,quota=allot(selected,t0)
    run('Reallocate',key,post,selected,quota,len(nom-post))
    drop=sorted(initial-selected,key=lambda j:(j in nom,cityscore[j],-j))[:len(selected-initial)]
    keep=(initial|selected)-set(drop)
    assert selected<=keep and len(keep)==reviews and len(keep-initial)==len(selected-initial)
    run('Keep',key,keep,selected,q,len(nom-keep))
  if rep%20==0:print(city,target,rep,len(lines),round(time.monotonic()-start,1),flush=True)
 verify(city,'rural',callback=experiment)
 a=pd.DataFrame(lines)
 assert len(a)==5*(13*(200 if target=='Common' else 100) if city=='Wuhan' else 9*200)
 return a
def summary(df):
 data=[]
 for (city,target,offset),d in df.groupby(['city','target','offset']):
  one=d.pivot(index='rep',columns=['mode','version'],values='success')
  b=one['Original','Base']
  for mode in ('Reallocate','Keep'):
   q=one[mode,'Scoped'];z=one[mode,'Unscoped']
   g=d[(d['mode']==mode)&(d.version=='Scoped')]
   data.append(dict(city=city,target=target,offset=offset,mode=mode,partitions=len(b),base=int(b.sum()),scoped=int(q.sum()),
      gained=int((q>b).sum()),lost=int((q<b).sum()),unscoped=int(z.sum()),added=int((z>q).sum()),removed=int((z<q).sum()),
      switches=int((q!=z).sum()),displaced=int(g.dropped_nominees.gt(0).sum())))
 return pd.DataFrame(data)
if __name__=='__main__':
 output.mkdir(parents=True,exist_ok=True)
 allcities=[]
 for city in ['Wuhan','Changsha']:
  complete=pd.concat([replay(city,term) for term in ('Local','Common','District')])
  complete.to_csv(output/(city+'_rotation.csv'),index=False)
  allcities.append(complete)
 dd=pd.concat(allcities)
 s=summary(dd);s.to_csv(output/'rotation_counts.csv',index=False)
 print(s.groupby(['city','target','mode'])[['scoped','unscoped','switches']].agg(['min','max']).to_string())
