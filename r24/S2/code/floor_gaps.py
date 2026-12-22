"""Where a different list of the same length suffices, conditional on a common minimum."""
from common import *
from check_portable import decode
import sys
GRID=np.arange(1,2001)/100.
def run(city):
 b=read(city+'_absolute_ranges').sort_values('rep')
 a=read(city+'_rural_frontier',dtype={'list_code':str,'selected':str}).set_index(['rep','menu']).sort_index()
 assert len(b)==len(a)==1400 and a.index.is_unique
 # Verify that a witnessed full-list choice can be invited at the restricted cap.
 seen=[]
 for i in range(1,201):
  ex=a.loc[i]
  x=ex.loc['O']
  allsites=set(decode(x.list_code))
  chosen=set(decode(x.selected)) if x.success else set()
  assert chosen<=allsites and len(chosen)<=x.openings
  for k in sorted(ex.index):
   p=ex.loc[k]
   old=set(decode(p.list_code));cap=len(old)
   assert old<=allsites and cap>=x.openings and abs(p.target-x.target)<1.e-6
   if k!='O':assert cap==int(p.review)
   absent=chosen-old
   # Prefer all original invitations except enough unused ones to make room.
   keep=old-set(sorted(old-chosen)[:len(absent)])
   new=keep|chosen
   assert chosen<=new<=allsites and len(new)==cap
   seen.append(dict(city=city,menu=k,rep=i,cap=cap,openings=int(x.openings),plan=len(chosen),
      changed=len(absent) if x.success else None,invitation=' '.join(map(str,sorted(new))) if x.success else ''))
 def rates(k):
  q=b[b.menu==k]
  assert q.rep.tolist()==list(range(1,201))
  return q[['lo','hi']].fillna(-1).to_numpy()
 left=0;right=1
 full=rates('O')
 out=[]
 for k in sorted(b.menu.unique()):
  own=rates(k)
  assert (own[:,left]<=full[:,right]+1e-7).all(),(city,k)
  lo=own[:,left,None]>=GRID
  hi=own[:,right,None]>=GRID
  # A proven success under a restricted list is also a full-search success.
  upper=full[:,right,None]>=GRID
  lower=(full[:,left,None]>=GRID)|lo
  hi=hi&upper
  assert not (lo&~upper).any() and not (lo&~hi).any()
  y=lo.sum(0);z=(~hi&lower).sum(0);w=(~upper).sum(0)
  if k=='O':assert not z.any()
  r=pd.DataFrame(dict(city=city,menu=k,level=GRID,passes=y,can_relist=z,open_fails=w,
     unresolved=200-y-z-w,passes_upper=hi.sum(0),open_passes=lower.sum(0),open_upper=upper.sum(0)))
  assert r.unresolved.min()>=0
  out.append(r)
 allcounts=pd.concat(out,ignore_index=True)
 save(pd.DataFrame(seen),city+'_floor_witnesses')
 save(allcounts,city+'_floor_gaps')
 print(city,len(allcounts),'rates and menus, undecided',allcounts.unresolved.sum(),flush=True)
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
