"""Check the decomposition using ordered solution bounds and same-length invitations."""
from common import *
from check_portable import decode
import sys
def run(city):
 q=read(city+'_floor_gaps').set_index(['menu','level']).sort_index()
 w=read(city+'_floor_witnesses',dtype={'invitation':str}).set_index(['rep','menu'])
 a=read(city+'_rural_frontier',dtype={'list_code':str,'selected':str}).set_index(['rep','menu']).sort_index()
 x=read(city+'_absolute_ranges').set_index(['rep','menu']).sort_index()
 d=read(city+'_absolute_levels').set_index(['menu','level'])
 assert len(q)==14000 and len(w)==len(a)==len(x)==1400
 assert all(j.index.is_unique for j in (q,w,a,x,d))
 for key,p in w.iterrows():
  i,k=key
  r=a.loc[key];o=a.loc[(i,'O')]
  assert p.openings==r.openings==o.openings
  old=set(decode(r.list_code));accepted=set(decode(p.invitation))
  assert len(old)==p.cap and (p.cap==r.review or k=='O')
  if not o.success:
   assert not accepted and pd.isna(p.changed)
   continue
  assert len(accepted)==p.cap and accepted<=set(decode(o.list_code))
  chosen=set(decode(o.selected))
  assert len(chosen)==p.plan<=p.openings and chosen<=accepted
  assert len(accepted-old)==len(old-accepted)==p.changed
  if r.success and o.rate*10>x.loc[key,'hi']+2e-7:assert p.changed>0
  if not r.success:assert p.changed>0
 def bounds(key):
  r=x.xs(key,level='menu').sort_index()
  return r.lo.fillna(-1).values,r.hi.fillna(-1).values
 def count(y):
  return 200-np.searchsorted(np.sort(y),v,side='left')
 L,H=bounds('O')
 summary=[]
 for key in sorted(x.index.get_level_values('menu').unique()):
  g=q.loc[key]
  v=g.index.to_numpy()
  assert v.tolist()==[i/100. for i in range(1,2001)]
  l,h=bounds(key)
  assert np.array_equal(g.passes,count(l))
  assert np.array_equal(g.passes_upper,count(np.minimum(h,H)))
  assert np.array_equal(g.open_passes,count(np.maximum(l,L)))
  assert np.array_equal(g.open_upper,count(H))
  # Count rates strictly above a restricted upper bound and at or below a full lower bound.
  diff=np.zeros(2001,dtype=int)
  for left,right in zip(h,L):
   if right<=left:continue
   start,end=np.searchsorted(v,[left,right],side='right')
   diff[start]+=1;diff[end]-=1
  assert np.array_equal(g.can_relist,diff.cumsum()[:-1])
  assert (g.open_fails+g.open_upper==200).all()
  assert (g.passes+g.can_relist+g.open_fails+g.unresolved==200).all() and (g.unresolved>=0).all()
  for j,r in d.loc[key].iterrows():
   assert g.at[j,'passes']==r.permitted and g.at[j,'passes_upper']<=r.possible
  summary.append(dict(city=city,menu=key,partitions=200,rates=2000,unresolved=int(g.unresolved.sum())))
 save(pd.DataFrame(summary),city+'_floor_verified')
 print(city,'checked 1400 invitations and 2,800,000 comparisons at 0.01 per thousand')
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
