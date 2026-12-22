"""Explain recruitment failures by opening every reviewed site at the original targets."""
from common import *
from check_portable import verify
import sys
def run(city):
 nm=city+'_union_'
 lists=read(city+'_transfer_losses').set_index(['rep','menu','standard']).sort_index()
 fixed=read(city+'_absolute_ranges').set_index(['rep','menu']).sort_index()
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 labels=np.load(root/(city+'_rural.npz'))['labels'].astype(str)
 rows=[]
 def audit(i,menus,A,w,den,target,B,from_set,attained):
  assert (den[:-2]>0).all()
  for menu in ('D','G','N','O','SD','SN','RN'):
   sites=tuple(sorted(menus[menu]))
   a=A[:,sites]
   counts=np.asarray(a.sum(1)).ravel()
   u=w[counts>0].sum(axis=0)
   only=counts==1
   minus=a[only].T@w[only]
   assert (minus>=-1.e-6).all() and (minus<=u+1.e-6).all()
   after=np.maximum(0,u[None,:]-minus)
   initial=100*u[:-2]/den[:-2]
   rates=100*after[:,:-2]/den[:-2]
   total=float(u[:-3].sum())
   after_total=after[:,:-3].sum(1)
   for goal in ['district_half','rural_half','rural_quarter','fixed2']:
    if goal=='fixed2':
     r=fixed.loc[i,menu];rate=.2
     assert r.lo>=2 or r.hi<2 or not r.success
     passes=bool(r.lo>=2);resistant=None
    else:
     r=lists.loc[i,menu,goal]
     if not r.positive:continue
     rate=r.rate
     passes=bool(r.initial);resistant=bool(r.robust) if passes else None
    required=r.target
    assert rate>0
    active=(goal!='district_half')
    short=initial<rate-3.e-7
    t=bool(total+4.e-5<required);d=bool(short[:-1].any());s=bool(active and short[-1])
    dt=rates<rate-3.e-7
    ft=after_total+4.e-5<required;fd=dt[:,:-1].any(axis=1);fr=dt[:,-1]&active
    lost=ft|fd|fr
    assert not passes or not (d or s or t),(city,i,menu,goal)
    assert not resistant or not lost.any(),(city,i,menu,goal)
    state='success' if passes else 'all listed fail' if t or d or s else 'opening limit'
    reply='not tested' if resistant is None else 'protected' if resistant else 'all remaining fail' if lost.any() else 'opening limit'
    when=lambda a:' '.join(labels[np.asarray(a,dtype=bool)])
    rows.append(dict(city=city,rep=i,menu=menu,goal=goal,review=len(sites),target=required,minimum=rate,
     full_total=total,full_district=initial[:-1].min(),full_rural=initial[-1],state=state,
     total_short=t,district_short=d,rural_short=s,short_districts=when(short[:-1]),
     zero_districts=when(initial[:-1]==0),zero_rural=initial[-1]==0,
     after_total=after_total.min(),after_district=rates[:,:-1].min(),after_rural=rates[:,-1].min(),
     reply=reply,one_fatal=int(lost.sum()),total_fatal=int(ft.sum()),district_fatal=int(fd.sum()),
     rural_fatal=int(fr.sum()),affected=when(dt[:,:-1].any(axis=0))))
 verify(city,'rural',callback=audit)
 a=pd.DataFrame(rows)
 save(a,nm+'cases')
 summary=[];places=[]
 for (goal,k),b in a.groupby(['goal','menu']):
  yes=b.state.eq('success');fatal=b.reply.eq('all remaining fail')
  pooled=b.state.eq('all listed fail')
  entry=dict(city=city,goal=goal,menu=k,partitions=len(b),success=yes.sum(),
   open_more=b.state.eq('opening limit').sum(),union_fails=pooled.sum(),
   missing_total=b.total_short.sum(),missing_district=b.district_short.sum(),missing_rural=b.rural_short.sum(),
   district_empty=b.zero_districts.ne('').sum(),rural_empty=b.zero_rural.sum(),
   protected=b.reply.eq('protected').sum() if goal!='fixed2' else None,
   open_more_after=b.reply.eq('opening limit').sum() if goal!='fixed2' else None,
   union_fragile=fatal.sum() if goal!='fixed2' else None,
   lost_total=(fatal&b.total_fatal.gt(0)).sum(),lost_district=(fatal&b.district_fatal.gt(0)).sum(),
   lost_rural=(fatal&b.rural_fatal.gt(0)).sum(),lost_rural_alone=(fatal&b.rural_fatal.gt(0)&b.district_fatal.eq(0)&b.total_fatal.eq(0)).sum())
  if goal=='fixed2':
   for field in ['lost_total','lost_district','lost_rural','lost_rural_alone']:entry[field]=None
  summary.append(entry)
  for label in labels:
   places.append(dict(city=city,goal=goal,menu=k,district=label,initial=b.short_districts.str.contains(label).sum(),
     zero=b.zero_districts.str.contains(label).sum(),after=(fatal&b.affected.str.contains(label)).sum() if goal!='fixed2' else None))
 t=pd.DataFrame(summary)
 save(t,nm+'summary');save(pd.DataFrame(places),nm+'districts')
 print(t.query('goal=="rural_half"').to_string(index=False),flush=True)
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
