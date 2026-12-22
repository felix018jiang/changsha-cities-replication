"""Rebuild alternative nominations with the public profile and check feasibility claims."""
from common import *
from check_portable import verify,decode,close
from independent_bound import one
from scipy.sparse import load_npz
import sys
def run(city):
 tag=city+'_quota'
 trial=read(tag,dtype={'shares':str,'selected':str,'list_code':str})
 assert len(trial)==2400 and not trial.duplicated(['rep','menu','scheme','standard']).any()
 b=read(city+'_transfer_losses').set_index(['rep','menu','standard'])
 op=load_npz(D/'profiles'/(city+'_rural_air.npz'))
 cert=[];checked=[]
 def runrep(i,choices,A,weights,den,target,B,output,attained):
  part=trial[trial.rep==i]
  n=len(den)-3
  values=op.astype(float).T@weights
  total=values[:,-3:].sum(axis=1)
  review=len(choices['N'])
  rank=lambda s,v:sorted(s,key=lambda j:(-v[j],j))
  require=int(review*den[-3]/sum(den[-3:])+.5)
  chosen=set(j for j in rank(choices['O'],values[:,-3])[:require] if values[j,-3]>0)
  for a in part.itertuples():
   ref=b.loc[i,a.menu,a.standard]
   close(ref.rate,a.rate);close(ref.target,a.target)
   assert ref.positive==a.positive
   outset=chosen.copy() if a.menu=='SN' else set()
   k=review-len(outset)
   available=choices['O']-outset
   if a.scheme=='rotate':shares=[k//n+int(((h+1-i)%n)<k%n) for h in range(n)]
   else:
    pop=den[:-3]
    counts=[k*v/sum(pop) for v in pop]
    shares=[int(v) for v in counts]
    for h in sorted(range(n),key=lambda j:(shares[j]-counts[j],j))[:k-sum(shares)]:shares[h]+=1
   assert ' '.join(map(str,shares))==a.shares
   for d,q in enumerate(shares):
    outset.update(j for j in rank(available,values[:,d])[:q] if values[j,d]>0)
   outset.update(rank(available-outset,total)[:review-len(outset)])
   assert len(outset)==review and set(decode(a.list_code))==outset
   assert len(outset-choices[a.menu])==a.changes
   if not a.positive:
    assert pd.isna(a.initial) and pd.isna(a.attained)
    continue
   assert ref.initial==a.initial
   third=a.standard.startswith('rural')
   if a.attained:
    choices['example']=outset
    attained(a.selected,'example',B,a.target,a.rate,third)
    checked.append(1)
   else:
    groups=weights[:,:-2 if third else -3]
    total_mass=weights[:,-3:].sum(1)
    how,cap=one(A,outset,np.column_stack([groups,total_mass]),np.r_[a.rate*groups.sum(0)/100,a.target],B)
    cert.append(dict(rep=i,menu=a.menu,scheme=a.scheme,standard=a.standard,method=how,bound=cap))
  if i%50==0:print(i,len(checked),len(cert),flush=True)
 verify(city,'rural',callback=runrep)
 assert len(checked)+len(cert)==trial.positive.sum()
 if cert:save(pd.DataFrame(cert),tag+'_negative')
 dump(dict(attain=len(checked),infeasible=len(cert),review=len(trial)),V/(tag+'.json'))
if __name__=='__main__':
 for city in sys.argv[1:]:run(city)

