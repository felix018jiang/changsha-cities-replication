"""Audit the district check using the saved rural reserve, regional union failures and raw origin profiles."""
from common import *
from check_portable import decode,close
from independent_bound import one
from scipy.sparse import load_npz
import sys
def run(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem=city+'_rural'
 z=np.load(root/(stem+'.npz'))
 M=z['mass']
 A=load_npz(root/(stem+'_cover.npz')).astype(int)
 J=load_npz(root/(stem+'_air.npz')).astype(float)
 labels=z['labels'].astype(str)
 lists=read(city+'_return_lists',dtype={'selected':str,'invited':str})
 initial=read(city+'_union_cases',keep_default_na=False).query('goal=="rural_half" and menu=="SD"').set_index('rep')
 full=read(city+'_rural_frontier',dtype={'list_code':str}).set_index(['rep','menu'])
 outcomes=read(city+'_transfer_losses').query('standard=="rural_half" and menu=="O"').set_index('rep')
 assert len(lists)==4*len(initial)==4*int(outcomes.positive.sum())
 assert not lists.duplicated(['rep','method','per_district']).any()
 proofs=[]
 for i,x in lists.groupby('rep'):
  ref=initial.loc[i]
  candidates=np.array(decode(full.loc[(i,'O')].list_code))
  sd=full.loc[(i,'SD')]
  old=set(decode(sd.list_code))
  avail=np.setdiff1d(candidates,sorted(old))
  miss=ref.short_districts.split()
  assert len(x)==4
  mask=np.ones(A.shape[1],int);mask[candidates]=0
  weights=M*(A@mask==0)[:,None]
  W=np.c_[weights[:,:-2],weights[:,-3:].sum(1)]
  req=np.r_[W.sum(0)[:-1]*ref.minimum/100,ref.target]
  S=J.T@W
  sortedR=candidates[np.argsort(-S[candidates,-2],kind='stable')]
  rural=sortedR[S[sortedR,-2]>0][:int(.5+len(old)*req[-2]/(req[:-2].sum()))]
  assert len(rural)==sd.slots and set(rural)<=old
  to_drop=sorted(old-set(rural),key=lambda j:(S[j,-1],-j))
  checked={}
  for r in x.itertuples():
   assert r.reserved==len(rural) and r.review==len(old) and r.openings==sd.openings
   close(r.total,ref.target);close(r.rate,ref.minimum)
   assert r.initial==(ref.state=='success')
   assert r.short_before==len(miss)
   priority=[]
   score=(A if r.method=='Walk' else J)[:,avail].T@weights[:,:-3]
   for col,name in enumerate(labels):
    if name not in miss:continue
    ordered=np.argsort(-score[:,col],kind='stable')
    priority.extend((j,col,int(avail[v])) for j,v in enumerate(ordered[:r.per_district]) if score[v,col]>0)
   add=[]
   for _,_,j in sorted(priority):
    if j not in add and len(add)<len(to_drop):add.append(j)
   assert r.changes==len(add)
   invite=decode(r.invited)
   assert set(invite)==old.union(add)-set(to_drop[:len(add)]) and len(invite)==len(old)
   gain=W[A[:,list(invite)].sum(1).A1>0].sum(0)
   fails=set(labels[100*gain[:-2]/W[:,:-2].sum(0)+3e-7<ref.minimum])
   assert len(fails)==r.short_after and len(fails-set(miss))==r.new_short
   selected=decode(r.selected)
   assert bool(selected)==r.success and len(selected)<=sd.openings and set(selected)<=set(invite)
   assert not r.initial or r.success and r.changes==0
   if selected:
    assert outcomes.loc[i].initial
    actual=W[A[:,list(selected)].sum(1).A1>0].sum(0)
    assert np.all(actual+3.e-5>=req)
    how,bound='plan',None
   elif not add:
    assert ref.state!='success'
    how,bound='original list',None
   elif not outcomes.loc[i].initial:
    how,bound='open search fails',None
   else:
    if invite not in checked:checked[invite]=one(A,invite,W,req,r.openings)
    how,bound=checked[invite]
   proofs.append(dict(city=city,rep=i,method=r.method,per_district=r.per_district,check=how,bound=bound))
 x=read(city+'_return_summary')
 assert len(x)==4
 for row in x.itertuples():
  part=lists[(lists.method==row.method)&(lists.per_district==row.per_district)]
  assert len(part)==row.cases==len(initial)
  if not len(part):continue
  assert (row.initial,row.flagged,row.revised)==(part.initial.sum(),part.short_before.gt(0).sum(),part.changes.gt(0).sum())
  assert row.maximum==part.changes.max() and row.median==np.median(part.changes)
  assert row.new_short==sum(part.new_short>0)
  assert row.success==part.success.sum() and row.success-row.initial==row.gain and row.loss==0
 save(pd.DataFrame(proofs,columns=['city','rep','method','per_district','check','bound']),city+'_return_verified')
 print(city,len(proofs),'district check comparisons verified',flush=True)
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
