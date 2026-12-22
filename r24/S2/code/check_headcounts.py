"""Use the paired matrices to check every positive decision on both sets of absolute obligations."""
from common import *
from scipy.sparse import load_npz
from check_portable import decode,close
from independent_bound import one
from upper_integer import solve
import sys
def run(city):
 root=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 stem=root/(city+'_matched_walks')
 near,far=[load_npz(str(stem)+s).astype(np.int32) for s in ['_near.npz','_far.npz']]
 mass=np.load(str(stem)+'.npz')['mass']
 before=read(city+'_rural_siting').query("menu=='O'").set_index('rep')
 now=read(city+'_policy_losses',dtype={'list_code':str}).set_index(['rep','menu'])
 claimed=read(city+'_double_targets').set_index(['rep','menu'])
 def plans(tag):
  path=R/(city+'_'+tag+'.csv')
  if not path.exists():return {}
  return {k:list(d.itertuples()) for k,d in read(path.stem,dtype={'selection':str}).groupby(['rep','menu'])}
 original=plans('policy_replies');more=plans('double_plans')
 seen=set();counter=[]
 for i in range(1,201):
  c=before.loc[i];d=now.loc[i,'O']
  if not (c.positive_floor and d.positive):continue
  allow=decode(d.list_code)
  active=np.ones(far.shape[1],np.int32);active[list(allow)]=0
  H1=near@active==0;H2=far@active==0
  assert (H1|~H2).all()
  p=mass[H1].sum(0);q=mass[H2].sum(0);close(p[-3],c.gap_sparse)
  floor=np.r_[np.maximum(c.rate_required*p[:-2],d.rate*q[:-2])/100,max(c.total_required,d.target)]
  credits=np.column_stack([mass[:,:-2],mass[:,-3:].sum(1)])*H2[:,None]
  for k in ['G','D','N','O','SD','SN','RN']:
   key=i,k;a=now.loc[key];t=claimed.loc[key];seen.add(key)
   assert a.initial==t.initial and a.robust==t.robust
   assert t.city==city and (not t.protected or t.both and t.robust) and (not t.both or t.initial)
   listed=set(decode(a.list_code))
   s=set(listed);n=0
   add=more.get(key,[])
   assert len(add)==t.extra
   for r in original.get(key,[])+add:
    slots=decode(r.selection)
    assert set(slots)<=listed and len(slots)<=d.openings
    x=np.zeros(len(active),np.int32);x[list(slots)]=1
    gain=credits.T@(far@x>0)
    yes=bool(np.all(gain+4.e-5>=floor))
    if hasattr(r,'absent'):assert yes and (pd.isna(r.absent) or r.absent not in slots)
    if yes:s.intersection_update(slots);n+=1
   assert n==t.usable and (n>0)==t.both and (not s)==t.protected
   if t.protected:continue
   if not a.initial:assert t.status=='failed new test';continue
   if not a.robust and t.both:
    assert a.missing==t.loss and t.loss in s
    continue
   test=listed.copy()
   if t.both:
    assert t.loss in s
    test.remove(t.loss)
   else:assert pd.isna(t.loss)
   try:how,up=one(far,test,credits,floor,a.openings,seconds=30)
   except RuntimeError:how,up=solve(far,test,credits,floor,a.openings,seconds=90)
   counter.append(dict(city=city,rep=i,menu=k,both=t.both,loss=t.loss,proof=how,upper=up))
 assert set(claimed.index)==seen and len(claimed)==len(seen) and set(more)<=seen
 if counter:save(pd.DataFrame(counter),city+'_double_proofs')
 print(city,len(seen),'paired evaluations',sum(len(y) for y in more.values()),'additional witnesses',len(counter),'separate bounds')
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
