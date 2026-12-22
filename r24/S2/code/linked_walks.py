"""Place different sources of service evidence on the existing municipal walk network."""
from common import *
from profiles import recover
from frontier import paired
from optimizer import ids,Problem,TOL,PTOL
from attain import attainable
import sys
def define(labels):
 h=read('Nanchang_links',D).query('linked and group=="April roster"').set_index('record')
 site=set(h.index);addr=set(h.index[h.specific_address])
 assert site==set(labels.query('city=="Nanchang"').record)
 scored=read('county_assessments',D).query('quarter=="2026Q2"')
 out=set(scored[scored.state.str.contains('not operating')].site)
 visits=read('wuhan_attendance').query('approved_visits>0')
 wh=set(labels.query('city=="Wuhan"').record)
 assert wh<=set(visits.id)
 xt=set(labels.query('city=="Xiangtan"').record)
 return [('Nanchang','July out',site&out,True),('Nanchang','July out with address',addr&out,True),
         ('Wuhan','Approved volume',wh,False),('Xiangtan','May openings',xt,False)]
def places(labels,city,names,drop):
 x=labels.query('city==@city and record in @names').dropna(subset=['location'])
 take=set()
 for j,u in x.groupby('location'):
  if not drop or len(u)==u.members.iloc[0]:take.add(int(j))
 return take

def geography():
 labels=read('linked_locations',D)
 rows=[]
 for city,test,names,drop in define(labels):
  group=labels.query('city==@city')
  place=places(labels,city,names,drop)
  region=group.region.unique().item()
  v=recover(city+'_rural')
  home=int(group.region_index.unique().item())
  w=v.mass[:,home];n=w.sum();all_locs=v.cover.getnnz(axis=1)
  selected=v.cover[:,sorted(place)].getnnz(axis=1)
  kept=all_locs-selected
  total=v.mass[:,:-3].sum(1)
  initial=w[all_locs>0].sum()
  any_visit=w[selected>0].sum()
  rely=w[(selected>0)&(kept==0)].sum()
  rows.append(dict(city=city,area=region,scope=test,withhold=drop,named=len(names),locations=len(place),
   codes=ids(place),region_index=home,municipal_near=total[selected>0].sum(),municipal_only=total[(selected>0)&(kept==0)].sum(),age60=n,before=initial,before_pct=100*initial/n,near=any_visit,
   near_pct=100*any_visit/n,only=rely,only_of_covered=100*rely/initial,
   remaining_pct=100*w[kept>0].sum()/n if drop else None))
 t=pd.DataFrame(rows)
 save(t,'linked_walks')
 print(t.drop(columns=['codes']).round(2).to_string(index=False))

def promises():
 city='Nanchang';labels=read('linked_locations',D)
 masks=[(s,places(labels,c,v,True)) for c,s,v,drop in define(labels) if drop]
 trials=read(city+'_transfer_losses').set_index(['rep','standard','menu'])
 rows=[];plans=[]
 for i,c,_,_,ref in paired(city,'rural'):
  for typ,loss in masks:
   for k in ('G','D','N','SD','O'):
    allowed=set(c.candidates[c.menus[k]])
    have=allowed&loss
    sub=type(c)(**vars(c));sub.menus=dict(c.menus)
    sub.menus[k]=np.array([j for j in c.menus[k] if c.candidates[j] not in loss],dtype=int)
    p=Problem(sub,k)
    for goal in ('district_half','rural_half'):
     original=trials.loc[i,goal,k]
     info=dict(rep=i,scope=typ,menu=k,standard=goal)
     positive=bool(original.positive);works=positive and bool(original.initial)
     if not positive:status='zero floor'
     elif not works:status='initial failure'
     elif not have:status='unaffected'
     else:
      benefit,how=attainable(p,float(original.rate),float(original.target),goal=='rural_half',timeout=80)
      assert how!='unresolved'
      status='retained' if benefit is not None else 'lost'
      if benefit is not None:
       plans.append(dict(**info,selected=benefit.sites,total=benefit.total,minimum=benefit.rate,rural=benefit.sparse))
     rows.append(dict(**info,offered=len(allowed),removed=len(have),affected=ids(have),positive=positive,initial=works,
          retained=status in ['retained','unaffected'],state=status))
 t=pd.DataFrame(rows)
 save(t,'linked_losses')
 save(pd.DataFrame(plans,columns=['rep','scope','menu','standard','selected','total','minimum','rural']),'linked_portfolios')
 report=t.assign(exposed=t.initial&t.removed.gt(0),several=t.initial&t.removed.gt(1)).groupby(['scope','standard','menu']).agg(
       positive=('positive','sum'),initial=('initial','sum'),exposed=('exposed','sum'),several=('several','sum'),retained=('retained','sum')).reset_index()
 report['lost']=report.initial-report.retained
 print(report.to_string(index=False));save(report,'linked_outcomes')
if __name__=='__main__':
 geography()
 promises()
