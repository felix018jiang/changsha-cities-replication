"""Verify the WEDZ geography and independently check Hannan outcomes at the same thresholds."""
from common import *
from check_portable import decode,verify,close
from scipy.sparse import load_npz
from independent_bound import one
import sys
def run(spec):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 def inputs(tag):
  name='Wuhan_'+tag;args=np.load(root/(name+'.npz'))
  return (args['mass'],args['district'],load_npz(root/(name+'_cover.npz')).astype(int),load_npz(root/(name+'_air.npz')).astype(int),
    read(name+'_siting',dtype={'list_code':str}).set_index(['rep','menu']).sort_index())
 m,h,A,J,start=inputs('rural');mass,assign,B,K,main=inputs(spec)
 stats=read('Wuhan_zone_definition').set_index('spec').loc[spec]
 moved=read('Wuhan_zone_sources').query('spec==@spec').set_index('prior')
 assert (A!=B).nnz==0 and (J!=K).nnz==0
 np.testing.assert_array_equal(m[:,-3:],mass[:,-3:])
 assert (m[:,8]<=mass[:,8]+1.e-7).all()
 for i in range(13):
  row=moved.loc['D%02d'%(i+1)]
  if i!=8:
   assert (m[:,i]+1.e-7>=mass[:,i]).all()
   close((m[:,i]-mass[:,i]).sum(),row.older)
  else:close(m[:,i].sum(),row.older)
 close(mass[:,8].sum(),stats.older)
 close(mass[A.getnnz(axis=1)>0,8].sum(),stats.covered)
 close(100*stats.covered/stats.older,stats.coverage,1.e-6)
 close(stats.older,stats.boundary_older+stats.retained_outside)
 direct=np.flatnonzero(A.T@mass[:,8]>0)
 prior,=np.flatnonzero(A.T@m[:,8]>0)
 assert int((assign==8).sum())==stats.drawing_pool and len(direct)==stats.serving
 links=read('linked_locations',D).query('city=="Wuhan"')
 assert prior==links[links.record=='WH04'].location.item()
 if spec=='rural':
  r=read('Wuhan_hannan_connections')
  assert len(r)==22 and r.site_link.between(100,100.5,inclusive='right').all()
  for label,tag in [('standard','rural'),('longer rural','rural960')]:
   part=r[r.rule==label].copy()
   weights,_,cover,_,_=inputs(tag)
   hits=cover.T@weights[:,8]
   assert np.flatnonzero(hits>0).tolist()==[prior]
   close(part.loc[part.limit.isna(),'served'].item(),hits[prior])
   assert part.served.is_monotonic_increasing and part.home_check.is_monotonic_increasing
   for row in part.itertuples():
    close(row.total,weights[:,8].sum())
    close(row.served,0 if row.limit<row.site_link else row.home_check)
   assert part.query('limit==101').served.item()>0
  capped,_,cover,_,_=inputs('rurallinks100')
  assert (cover.T@capped[:,8]).sum()==0
 else:assert set(direct)==set(links.location)
 if spec=='zonedraw':
  np.testing.assert_array_equal(mass,inputs('zone7')[0])
  updated=h.copy();updated[direct]=8
  assert np.array_equal(assign,updated)
 else:
  assert np.array_equal(h,assign)
  np.testing.assert_allclose(start.total_required,main.total_required,atol=2.e-5,rtol=0)
  fixed=main.index.get_level_values('menu')!='N'
  assert (main.loc[fixed,'list_code']==start.loc[fixed,'list_code']).all()
 trials=read('Wuhan_'+spec+'_hannan',dtype={'includes':str,'excludes':str}).set_index(['rep','menu']).sort_index()
 assert trials.index.equals(main.index)
 tests=[]
 for i in range(1,201):
  full=main.loc[(i,'O')].list_code
  candidates=set(decode(full))
  base=np.ones(len(h),int);base[list(candidates)]=0
  active=(A@base)==0
  W=np.c_[mass[:,:-2],mass[:,-3:].sum(1)]*active[:,None]
  original=m[:,8]*active
  for key in ['G','D','N','O']:
   r=main.loc[(i,key)];p=trials.loc[(i,key)]
   allow=set(decode(r.list_code))
   assert p.listed==(prior in allow) and p.offered==(prior in candidates)
   if spec=='rural':assert p.offered==r.positive_floor
   assert p.eligible==(r.positive_floor and r.guarantee) and p.positive==r.positive_floor
   with_gain=decode(p.includes);without=decode(p.excludes)
   if not p.eligible:
    assert not (with_gain or without) and p.state==('no plan' if p.positive else 'zero target')
    continue
   assert p.state==('optional' if with_gain and without else 'mandatory' if with_gain else 'impossible')
   assert with_gain or without
   target=W.sum(0)*r.rate_required/100
   target[-1]=r.total_required
   for trial,need in [(with_gain,True),(without,False)]:
    limit=None
    if trial:
     assert set(trial)<=allow and len(trial)<=r.openings
     pos=(A[:,list(trial)].getnnz(axis=1)>0)
     assert (W[pos].sum(0)+3.e-5>=target).all() and (original[pos].sum()>0)==need
     how='plan'
    elif need:
     if prior not in allow:how='no listed route'
     else:
      take=np.asarray(A[:,prior].todense()).ravel()>0
      rest=W.copy();rest[take,:]=0.
      remaining=np.maximum(0,target-W[take].sum(0))
      assert remaining[-1]>0
      how,limit=one(A,allow-{prior},rest,remaining,r.openings-1)
    else:how,limit=one(A,allow-{prior},W,target,r.openings)
    tests.append(dict(spec=spec,rep=i,menu=key,gain=need,method=how,bound=limit))
 for q in read('Wuhan_'+spec+'_hannan_summary').itertuples():
  t=trials.xs(q.menu,level='menu')
  assert len(t)==200 and t.positive.sum()==q.positive and t.offered.sum()==q.offered
  assert q.success==q.mandatory+q.impossible+q.optional==t.eligible.sum()
  assert q.impossible==q.baseline+q.excluded+q.competing
  assert q.baseline==t[t.eligible&~t.offered].shape[0]
  assert q.excluded==t[t.eligible&t.offered&~t.listed].shape[0]
  for k in ['mandatory','impossible','optional']:assert getattr(q,k)==t.state.eq(k).sum()
 if spec!='rural':verify('Wuhan',spec)
 save(pd.DataFrame(tests,columns=['spec','rep','menu','gain','method','bound']),'Wuhan_'+spec+'_hannan_verified')
 print(spec,len(tests),'access tests checked',flush=True)
if __name__=='__main__':
 for k in sys.argv[1:] or ['rural','zone7','zoneouter','zonedraw']:run(k)
