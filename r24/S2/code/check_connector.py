"""Review the connection criterion, using fixed baseline eligibility and common municipal targets."""
from common import *
from scipy.sparse import load_npz,vstack
from check_portable import verify,close,decode
from independent_bound import one
from upper_integer import solve
from collections import defaultdict
import time,sys
def read_profiles(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 def summary(A,w):
  A=A.tocsr();A.sort_indices()
  out=defaultdict(lambda:np.zeros(w.shape[1]))
  for j in range(len(w)):
   out[tuple(A.indices[A.indptr[j]:A.indptr[j+1]])]+=w[j]
  return out
 base=root/(city+'_rural960')
 with np.load(str(base)+'.npz') as data:
  q=summary(load_npz(str(base)+'_cover.npz'),data['mass'])
  home=data['district']
 data={}
 for t in [50,100,200]:
  stem=root/(city+'_ends'+str(t))
  with np.load(str(stem)+'.npz') as z:
   mass=z['mass'];assert np.array_equal(home,z['district'])
  short=load_npz(str(stem)+'_near.npz').astype(np.int32)
  long=load_npz(str(stem)+'_far.npz').astype(np.int32)
  assert short.shape==long.shape and (short!=long.minimum(short)).nnz==0
  assert not (long-short).getnnz(axis=1)[mass[:,-2:].sum(1)>1e-8].any()
  v=summary(long,mass)
  assert v.keys()==q.keys()
  np.testing.assert_allclose([q[k] for k in v],list(v.values()),rtol=1.e-11,atol=1.e-5)
  data[t]=(mass,long,short)
 return data
def run(city):
 frame=read(city+'_connector_burden',dtype={'selection':str}).set_index('rep')
 cases=read(city+'_policy_losses').query("menu=='O'").set_index('rep')
 assert set(cases[cases.initial.eq(True)].index)==set(frame.index) and frame.index.is_unique
 data=read_profiles(city);rows=[];check=[];t0=time.monotonic()
 mass,far,near=data[100]
 paired=vstack([near,far],format='csr')
 def visit(rep,choices,A,w,den,target,B,output,attained):
  allocated=choices['O'];base=np.ones(A.shape[1],int);base[list(allocated)]=0
  r=target.rate_required;T=target.total_required
  threshold=den[-3]*r/100
  state=cases.loc[rep];prev=0.;pr2=0.
  for t,(raw,full,screened) in data.items():
   keep=screened.getnnz(axis=1)>0
   before=full@base==0
   close(raw[before,-3].sum(),den[-3])
   n=raw[keep,-3].sum()
   h=raw[keep&before,-3].sum()
   assert n+1.e-6>=prev and h+1.e-6>=pr2
   prev=n;pr2=h
   rows.append(dict(city=city,rep=rep,limit=t,positive=state.positive,initial=state.initial,
       full_analysed=n,coverage_pct=100*n/raw[:,-3].sum(),new_eligible=den[-3],new_ceiling=h,
       target=threshold,enough=bool(h>=threshold) if state.positive else None))
  if not state.positive or not state.initial:return
  q=frame.loc[rep]
  assert q.menu=='O' and q.city==city and q.after_loss==state.robust
  v=attained(q.selection,'O',B,T,r,True)
  plan=decode(q.selection);close(q.rate,r);close(q.total_target,T);close(q.rural_target,threshold)
  close(q.total_reached,v.total);close(q.long_reached,v.z[-3])
  active=far@base==0
  wt=mass*active[:,None]
  n=wt[near[:,plan].getnnz(axis=1)>0,-3].sum()
  close(q.near_max,n);assert q.near_suffices==(n>=threshold)
  close(q.min_excess,max(0.,threshold-n-1.e-4));close(q.min_share_pct,100*q.min_excess/threshold)
  urban=np.column_stack([wt[:,:-2],wt[:,-3:].sum(1)])
  money=np.vstack([np.column_stack([wt[:,-3],np.zeros_like(urban),wt[:,-3]]),np.column_stack([np.zeros(len(wt)),urban,urban[:,-1]])])
  goals=np.r_[n+.0001,den[:-2]*r/100.,T,0.]
  try:how,up=one(paired,allocated,money,goals,B,seconds=1.2)
  except RuntimeError:how,up=solve(paired,allocated,money,goals,B,seconds=60.)
  check.append(dict(city=city,rep=rep,method=how,upper=up))
  if len(check)%25==0:print(city,rep,len(check),round(time.monotonic()-t0,2),flush=True)
 verify(city,'rural960',callback=visit)
 report=pd.DataFrame(rows);save(report,city+'_connector_cases')
 assert len(check)==len(frame)
 if check:save(pd.DataFrame(check),city+'_connector_proofs')
 vals=[]
 for t,z in report.groupby('limit'):
  pos=z[z.positive]
  possible=z[z.initial.eq(True)]
  item=dict(city=city,limit=t,full_analysed=z.full_analysed.iloc[0],coverage_pct=z.coverage_pct.iloc[0],
     positive=len(pos),enough=pos.enough.eq(True).sum(),initial=len(possible),enough_initial=possible.enough.eq(True).sum())
  if t==100:
   item.update(joint=frame.near_suffices.eq(True).sum(),median_min_pct=frame.min_share_pct.median())
   assert item['joint']<=item['enough_initial']
  vals.append(item)
 z=pd.DataFrame(vals);save(z,city+'_connector_summary');print(z.round(2).to_string(index=False))
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
