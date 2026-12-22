"""Paired changes in rural geographic reach with a fixed service commitment."""
from common import *
import sys
def compare(city):
 a=read(city+'_internal_cases')
 assert len(a)==len(read(city+'_internal_checks'))
 out=[]
 for k in (['O','N'] if city=='Circles' else ['O','N','SD']):
  for h in ([720] if city=='Circles' else [720,960]):
   q=a[(a.menu==k)&(a.metres==h)]
   b=q[q.district_test.eq(True)];z=q[q.aggregate_test.eq(True)]
   if city=='Circles':
    which='open' if k=='O' else 'nominated'
    origin=read('smod_joint').query('menu==@which and threshold>1.e-7')
    assert len(b)==origin.original.sum() and len(z)==origin.extra_possible.sum()
    assert len(b)==len(q) and (z.groups==6).all()
   elif h==720:
    reg=read(city+'_transfer_losses').query('positive and menu==@k')
    for s,t in [('rural_half',z),('district_half',b)]:
     assert set(reg.loc[(reg.standard==s)&reg.initial.eq(True),'rep'])==set(t.rep)
   else:
    reg=read(city+'_policy_losses').query('positive and menu==@k')
    assert b.empty and set(reg.loc[reg.initial.eq(True),'rep'])==set(z.rep)
   same=z.most==z.groups;concentrated=z.least==1
   out.append(dict(city=city,metres=h,menu=k,two=len(b) if h==720 else None,none=int(b.zero.eq(True).sum()) if h==720 else None,
     three=len(z),one=concentrated.sum(),all_positive=same.sum(),extremes=(same&concentrated).sum(),
     ceiling=(z.attain_rate==z.groups).sum(),each=z.each.eq(True).sum(),have_sites=(z.groups==z.potential).sum(),
     large_all=(z.substantial==z.groups).sum(),large_possible=(z.substantial_possible==z.substantial).sum(),
     smallest=z.groups.min(),largest=z.groups.max(),median_groups=z.groups.median(),median_low=z.least.median(),median_high=z.most.median()))
 o=pd.DataFrame(out)
 assert (o.each<=o.ceiling).all() and (o.each<=o.all_positive).all() and (o.all_positive<=o.have_sites).all()
 save(o,city+'_internal_summary')
 print(o[['city','metres','menu','two','none','three','one','all_positive','extremes','each','median_low','median_high']].to_string(index=False))
def spread():
 c=read('spread_optima');checks=read('spread_checks')
 assert len(c)==len(checks)==715 and (c.sites==46).all()
 open0=read('Circles_internal_cases').query("aggregate_test and menu=='O'").set_index('rep')
 named=read('Circles_internal_cases').query("aggregate_test and menu=='N'").set_index('rep')
 t=c.pivot(index='rep',columns='k',values='total').sort_index()
 assert len(t)==125 and t[1].notna().all()
 out=[]
 for k in [0,1,2,3,4,5,6]:
  a=c[c.k==k];claim=a.difference
  assert set(t[k].dropna().index)==set(open0.index[open0.most>=k] if k else open0.index[open0.least==1])
  short=(named.most>=k if k else named.least==1).sum()
  out.append(dict(requirement=k,unrestricted=len(a),nominated=short,unchanged=(claim<1.e-5).sum(),costly=(claim>=1.e-5).sum(),
   median_total=a.total.median(),low=claim.min(),median=claim.median(),high=claim.max(),relative=a.share.median()))
 a=t.dropna(subset=[0,6]).copy()
 x=pd.DataFrame(dict(concentrated=a[0],wide=a[6],any_gain=a[1],delta=a[6]-a[0],loss=a[1]-a[6]))
 assert len(x)==21 and (x.loss>-1.e-5).all()
 counts=dict(n=len(x),wider_higher=(x.delta>1.e-5).sum(),wider_lower=(x.delta< -1.e-5).sum(),tie=(x.delta.abs()<=1e-5).sum(),
   median=x.delta.median(),low=x.delta.min(),high=x.delta.max(),first=int(x.index[0]))
 save(pd.DataFrame(out),'spread_summary');save(x.reset_index(),'spread_paired');save(pd.DataFrame([counts]),'spread_overlap')
 print(pd.DataFrame(out).round(2).to_string(index=False))
 print(counts)
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:
  compare(city)
  if city=='Circles':spread()
