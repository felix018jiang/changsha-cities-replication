"""Reconstruct the first-slot shortlists, audit gains and rule out missing successes."""
from common import *
from check_portable import verify,decode,close
from district_profiles import layer
from independent_bound import one
from scipy.sparse import vstack,load_npz,csr_matrix
from time import monotonic
import sys
def run(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 archive=read(city+'_rural_first',dtype={'admitted':str,'pair':str,'triple':str,'wide':str})
 assert len(archive)==1600 and not archive.duplicated(['distance','rep','menu']).any()
 out=[];stats=[];pairs=[];start=monotonic()
 standards=['two','three','available','universal']
 for tag,dist in [('rural',720),('rural960',960)]:
  data=archive[archive.distance==dist]
  m=data.set_index(['rep','menu'])
  ref=read(city+('_transfer_losses' if dist==720 else '_policy_losses'))
  if dist==720:ref=ref[ref.standard=='rural_half']
  ref=ref.set_index(['rep','menu'])
  x,_=layer(city,tag)
  J=load_npz(root/(city+'_'+tag+'_air.npz'))
  def step(i,lists,A,w,den,t,K,from_set,attained):
   Q=len(lists['N']);d=w.shape[1]-3
   mask=w.sum(1)>0
   V=x[:,:,0]*mask[:,None]
   np.testing.assert_allclose(V.sum(1),w[:,-3],rtol=1e-10,atol=1e-5)
   C=sorted(lists['O'])
   all_scores=J.T@w
   scores=all_scores[:,-3:].sum(1)
   general=sorted(C,key=lambda j:(-scores[j],j))
   nslots,left=divmod(Q,d)
   reference=A[:,C].getnnz(axis=1)>0
   candidate_weights=w[reference].sum(0)
   potential=V[reference].sum(0)>0
   needs=V.sum(0)>0
   req=np.r_[t.rate_required*den[:-3]/100,den[-3]*t.rate_required/100,t.total_required]
   hits=A.T@V[:,potential]>0
   more=vstack([A,csr_matrix(hits.T.astype(float))],format='csr')
   a=np.zeros((len(w)+hits.shape[1],d+4))
   a[:len(w),:d+2]=np.c_[w[:,:-3],w[:,-3],w[:,-3:].sum(1)]
   a[len(w):,d+2]=1
   a[:,d+3]=a.sum(1)
   for key in ['O','N','Direct','Walk']:
    y=m.loc[i,key]
    if key in lists:
     taken=lists[key];count=0
    else:
     ranked=(J if key=='Direct' else A).T@V
     taken=set();first=set()
     for j in range(d):
      count=nslots+int(j<left)
      ahead=[]
      if count:
       winner=min(C,key=lambda k:(-ranked[k,j],k))
       if ranked[winner,j]>0:ahead.append(winner)
       first.update(ahead)
      local=sorted([v for v in C if all_scores[v,j]>0 and v not in ahead],key=lambda k:(-all_scores[k,j],k))
      taken.update((ahead+local)[:count])
     taken.update([v for v in general if v not in taken][:Q-len(taken)])
     count=len(first)
     assert len(taken)==Q
    assert set(decode(y.admitted))==taken and len(taken)==y.reviews and count==y.reserved
    if key!='O':assert y.changed==len(taken-lists['N'])
    assert y.groups==needs.sum() and y.possible==potential.sum()
    got=A[:,sorted(taken)].getnnz(axis=1)>0
    assert y.present==(V[got].sum(0)>0).sum()
    if key=='Walk' and nslots>0:assert y.present==y.possible
    for nm,j in [('rural',-3),('centre',-1)]:
     before=candidate_weights[j];after=w[got,j].sum()
     close(y['old_'+nm],before);close(y['kept_'+nm],after);close(y[nm],prop(after,before))
    close(y.total,t.total_required);close(y.rate,t.rate_required)
    assert y.positive==t.positive_floor
    if not y.positive:
     assert all(pd.isna(y[h]) for h in standards)
     out.append(dict(distance=dist,rep=i,menu=key,verdict='zero reference'))
     continue
    if key in ('O','N'):assert bool(ref.loc[i,key].initial)==y.three
    assert bool(y.two)>=bool(y.three)>=bool(y.available)>=bool(y.universal)
    assert y.universal==(y.available and np.array_equal(needs,potential))
    reasons=[]
    for h,channel,units in [('two','pair',0),('three','triple',0),('available','wide',int(potential.sum()))]:
     r=np.r_[req,units,0]
     if h=='two':r[d]=0.
     if y[h]:
      sites=set(decode(y[channel]))
      assert sites<=taken and 0<len(sites)<=K
      actual=a[more[:,sorted(sites)].getnnz(axis=1)>0].sum(0)
      assert (actual+3.e-5>=r).all()
      bound='selection'
     elif reasons and reasons[-1]!='selection':bound='previous failure'
     else:
      assert not decode(y[channel])
      bound=one(more,taken,a,r,K)[0]
     reasons.append(bound)
    out.append(dict(distance=dist,rep=i,menu=key,verdict=' | '.join(reasons)))
   if i%50==0:print(city,dist,i,len(out),round(monotonic()-start,1))
  verify(city,tag,callback=step)
  b=read(city+'_internal_summary').query('metres==@dist').set_index('menu')
  for key in ['O','N','Direct','Walk']:
   g=m.xs(key,level='menu');z=g[g.positive]
   assert len(g)==200
   summary=dict(city=city,distance=dist,menu=key,n=len(g),positive=len(z),median_edits=g.changed.median(),
    den_rural=g.rural.notna().sum(),den_centre=g.centre.notna().sum(),median_rural=g.rural.median(),
    median_centre=g.centre.median(),some_each=(g.present==g.groups).sum(),all_available=(g.present==g.possible).sum())
   for s in standards:summary[s]=z[s].eq(True).sum()
   if key in ['O','N']:
    if dist==720:assert summary['two']==b.loc[key].two
    assert summary['three']==b.loc[key].three and summary['universal']==b.loc[key].all_positive
   stats.append(summary)
  for p,q in [('N','Direct'),('N','Walk'),('Direct','Walk')]:
   start0=m.xs(p,level='menu');end=m.xs(q,level='menu')
   assert start0.positive.equals(end.positive)
   for h in standards+['rural','centre']:
    if h in standards:
     before=start0.loc[start0.positive,h].astype(float);after=end.loc[end.positive,h].astype(float)
    else:
     before=start0[h].dropna();after=end[h].dropna()
    assert before.index.equals(after.index)
    delta=after-before
    pairs.append(dict(city=city,distance=dist,before=p,after=q,measure=h,n=len(delta),
      higher=(delta>1.e-7).sum(),lower=(delta< -1.e-7).sum(),tie=(delta.abs()<=1.e-7).sum(),median=delta.median()))
 assert len(out)==len(archive)
 save(pd.DataFrame(out),city+'_first_checks')
 save(pd.DataFrame(pairs),city+'_first_differences')
 a=pd.DataFrame(stats)
 save(a,city+'_rural_first_summary')
 print(a.round(2).to_string(index=False))
if __name__=='__main__':
 for city in sys.argv[1:] or list(META):run(city)
