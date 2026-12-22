"""How many openings would require exceptions to a local population guideline?
All candidate locations are initially allowed. No density proxy or short-list quota.
"""
from common import *
from frontier import paired
from profiles import recover
from optimizer import ids,TOL
from time import monotonic
from scipy.sparse import hstack,vstack,csr_matrix,eye
from scipy.optimize import milp,LinearConstraint,Bounds
import sys,warnings
cuts=(600,800,1000)
def inventory(city):
 d=recover(city+'_rural')
 pop=d.mass[:,:-3].sum(1)
 hit=d.cover.getnnz(axis=1)>0
 screen={'walk':d.cover.T@pop,'direct':d.air.T@pop}
 assert (screen['direct']+TOL>=screen['walk']).all()
 save(pd.DataFrame(dict(location=np.arange(d.cover.shape[1]),**screen)),city+'_market_population')
 groups=['Rural','Other','Centre','All']
 rows=[]
 for way,x in screen.items():
  for threshold in cuts:
   ok=x>=threshold
   left=d.cover[:,ok].getnnz(axis=1)>0
   for k,g in enumerate(groups):
    w=pop if g=='All' else d.mass[:,k-3]
    before=w[hit].sum();after=w[left].sum()
    rows.append(dict(city=city,metric=way,threshold=threshold,group=g,sites=len(x),eligible=ok.sum(),
     population=w.sum(),before=before,after=after,loss=before-after,retained=prop(after,before).item(),
     before_pct=prop(before,w.sum()).item(),after_pct=prop(after,w.sum()).item()))
 f=pd.DataFrame(rows)
 print(f.query('threshold==800')[['metric','group','sites','eligible','before','after','retained']].round(2).to_string(index=False),flush=True)
 save(f,city+'_market_inventory')
 return screen
def minimize(A,weights,required,K,marked):
 # Only the choice of opening locations is binary. The nonnegative union is
 # maximised implicitly by the lower bounds on the weighted sums.
 use=np.flatnonzero((A.getnnz(axis=0)>0))
 worth=np.flatnonzero(A.getnnz(axis=1)>0)
 z=A[worth][:,use]
 p,n=z.shape
 assert p>0 and n>0
 vals=weights[worth]
 L=vstack([hstack([-z.astype(float),eye(p)]),hstack([csr_matrix((vals.shape[1],n)),csr_matrix(-vals.T)]),
           csr_matrix(np.r_[np.ones(n),np.zeros(p)][None,:])],format='csr')
 bound=np.r_[np.zeros(p),-required+1e-7,K]
 c=np.r_[marked[use].astype(float),np.zeros(p)]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for presolve in (True,False):
   ans=milp(c,integrality=np.r_[np.ones(n),np.zeros(p)],bounds=Bounds(0.,1.),
     constraints=LinearConstraint(L,-np.inf,bound),
     options=dict(time_limit=100,mip_rel_gap=0.,mip_abs_gap=1.e-8,
     primal_feasibility_tolerance=1.e-9,mip_feasibility_tolerance=1.e-9,presolve=presolve))
   if ans.success or (ans.x is not None and ans.fun<ans.mip_dual_bound+.999999):
    take=use[np.flatnonzero(ans.x[:n]>.5)]
    if len(take)>K or abs(ans.fun-marked[take].sum())>1e-6:continue
    reach=weights[A[:,take].getnnz(axis=1)>0].sum(0)
    if (reach+2.e-6<required).any():continue
    return take
 raise RuntimeError((ans.message,n,K))
def solve(city):
 t0=monotonic()
 scores=inventory(city)
 T=read(city+'_transfer_losses').query('menu=="O"').set_index(['rep','standard'])
 cases=[]
 for i,c,_,_,ref in paired(city,'rural'):
  for rural in (False,True):
   std='rural_half' if rural else 'district_half'
   obs=T.loc[(i,std)]
   works=obs.positive and bool(obs.initial)
   end=-2 if rural else -3
   weights=np.column_stack([c.mass[:,:end],c.mass[:,-3:].sum(1)])
   levels=np.r_[c.den[:end]*obs.rate/100,obs.target]
   candidates=c.candidates
   for mode,q in scores.items():
    previous=-1
    for limit in cuts:
     exc=q[candidates]<limit
     info=dict(city=city,rep=i,standard=std,positive=obs.positive,initial=works,metric=mode,
        threshold=limit,offers=len(exc),eligible=int((~exc).sum()),K=c.B,target=obs.target,rate=obs.rate)
     if works:
      pos=minimize(c.mat,weights,levels,c.B,exc)
      chosen=candidates[pos]
      hit=c.mat[:,pos].getnnz(axis=1)>0
      value=c.mass[hit].sum(0)
      need=int(exc[pos].sum())
      assert need>=previous
      previous=need
      info.update(selected=ids(chosen),exceptions=need,actual=value[-3:].sum(),
       district=100*(value[:-3]/c.den[:-3]).min(),rural=prop(value[-3],c.den[-3]).item())
     cases.append(info)
  if i%40==0:print(city,i,'of 200',round(monotonic()-t0,2),flush=True)
 missing=['selected','exceptions','actual','district','rural']
 raw=pd.DataFrame(cases)
 for k in missing:
  if k not in raw:raw[k]=np.nan
 assert len(raw)==2400
 save(raw,city+'_market_cases')
 report=summarise(raw)
 save(report,city+'_market_totals')
 print(report.query('threshold==800').to_string(index=False),flush=True)
def summarise(raw):
 rows=[]
 for (city,std,mode,k),x in raw.groupby(['city','standard','metric','threshold']):
  e=x.exceptions.dropna().astype(int)
  pos=e[e>0]
  assert len(e)==x.initial.sum() and len(x)==200
  rows.append(dict(city=city,standard=std,metric=mode,threshold=k,positive=x.positive.sum(),initial=len(e),
     strict=(e==0).sum(),needs_exception=len(pos),one=(e==1).sum(),more=(e>1).sum(),
     minimum=pos.min(),median=pos.median() if len(pos) else np.nan,maximum=pos.max(),
     slots=x.K.unique().item(),eligible_median=x.eligible.median()))
 return pd.DataFrame(rows)
if __name__=='__main__':
 for city in (sys.argv[1:] or META):solve(city)
