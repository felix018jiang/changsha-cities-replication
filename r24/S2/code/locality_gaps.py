"""Account for blanks and complete locality losses in the published administrative labels."""
from common import *
from math import comb
def run():
 codes=read('locality_status',D)
 assert codes.unit.is_unique and (codes.unit//1000==codes.district).all()
 assert np.array_equal(codes.identified,codes.unit%1000!=0)
 assert (codes.reported==codes.blank+codes.excluded+codes.located).all()
 assert (codes.kitchen<=codes.reported).all() and (codes.reported>0).all()
 records=[];areas=[]
 for city,q in codes.groupby('city',sort=False):
  ref=read(city+'_directory_by_code').set_index('code')
  assert ref.collected.sum()==q.reported.sum() and ref.located.sum()==q.located.sum()
  expectation=0.
  for d,g in q.groupby('district'):
   n,b=g.reported.sum(),g.blank.sum()
   assert n==ref.loc[d,'collected'] and g.located.sum()==ref.loc[d,'located']
   local=g[g.identified];loss=local[local.blank==local.reported]
   e=sum(int(m)*comb(int(b),int(m))/comb(int(n),int(m)) for m in local.reported)
   expectation+=e
   areas.append(dict(city=city,district=d,reported=n,blank=b,units=len(local),lost=len(loss),unmapped=loss.reported.sum(),expected=e))
  y=q[q.identified];z=y[y.blank==y.reported];o=y[y.located==0]
  records.append(dict(city=city,records=q.reported.sum(),known=y.reported.sum(),codes=len(y),
     unknown=q.loc[~q.identified,'reported'].sum(),blank=q.blank.sum(),units_complete=(y.blank==0).sum(),
     partial=((y.blank>0)&(y.blank<y.reported)).sum(),empty=len(z),unmapped=z.reported.sum(),
     share=100*z.reported.sum()/q.blank.sum() if q.blank.sum() else None,expected=expectation,
     lost=len(o),lost_records=o.reported.sum(),largest=int(z.reported.max()) if len(z) else 0))
 x=read('pickup_sources')
 assert x.sha256.str.len().eq(64).all() and len(x)==9 and x.key.nunique()==8
 assert x.registrations.sum()==3238 and x.occasions.sum()==4223
 assert x.query("area=='Changqing Garden'").pickups.tolist()==[77,77]
 if 'Wuhan' in set(codes.city):
  t=x.dropna(subset=['locality']).merge(codes,on=['city'],how='inner')
  t=t[t.unit==t.locality]
  assert len(t)==6 and t[t.area=='Jinyinhu'].meal_sites.iloc[0]==8
  save(t[['area','date','key','reported','blank','located','kitchen','meal_sites','pickups','registrations','occasions']],'Wuhan_pickup_audit')
 frame=pd.DataFrame(records)
 save(frame,'locality_gaps');save(pd.DataFrame(areas),'locality_districts')
 print(frame.round(2).to_string(index=False))
if __name__=='__main__':run()
