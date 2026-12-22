"""Publication estimates and cross-module consistency checks. No pooling of municipalities."""
from common import *
import sys
SPECS='walk rural age core decile links100 stepfree walk540 walk1500 ruralair rural1500 rural540 rurallinks100 ruralfree roadscore ruralroadscore rural960fixed rural960'.split()
RULES=['G','D','N','O','SD','SN','RN']
def med(x):return x.median() if x.size else None
def yes(s):return int(s.eq(True).sum())
def check(b,v,t=1.e-5):
 assert abs(float(b)-float(v))<=t,(b,v)
def calibrations():
 keys={'grouped':'G','addresses':'D','nominated':'N','open':'O'}
 outcome=[];change=[];goals=[]
 for pop,stem in [('Z','matched'),('M','all_meal')]:
  a=read(stem+'_stability').query('promise=="two"')
  a=a.assign(menu=a.menu.map(keys))
  q=read(pop+'_ceilings').set_index('rep')
  cross=read(pop+'_sequence')
  assert len(q)==200 and (cross.groupby('rep').size()==26).all()
  b=a.assign(form='original',original_positive=a.positive)[['form','rep','menu','original_positive','positive','initial','robust']]
  f=pd.concat([b,cross[b.columns]],ignore_index=True)
  active=q[q.old_rate>1e-7]
  for selection,table in [('positive original',active),('all',q)]:
   tag=selection=='positive original'
   z=f[f.rep.isin(table.index)]
   u=table.old_total/table.total;v=table.old_rate/table.rate
   goals.append(dict(population=pop,partitions=selection,n=len(table),positive=len(active),
        original_total=med(table.old_total),max_total=med(table.total),median_total_share=100*med(u),
        total_above_90=(u>.9).sum(),original_rate=med(table.old_rate),max_rate=med(table.rate),
        median_rate_share=100*med(v),rate_above_half=(v>.5).sum()))
   for (form,k),h in z.groupby(['form','menu']):
    assert len(h)==len(table) and h.rep.is_unique
    key=dict(population=pop,partitions=selection,form=form,menu=k,n=len(h),positive=yes(h.positive))
    outcome.append(dict(**key,initial=yes(h.initial),robust=yes(h.robust)))
    if form=='original':continue
    old='original' if k in keys.values() else 'common'
    g={'E155':'N155','Q155':'G155'}.get(k,k[0])
    left=z[(z.form==old)&(z.menu==g)].set_index('rep')
    right=h.set_index('rep')
    for field in ('initial','robust'):
     x=left[field].sort_index();y=right[field].sort_index()
     assert x.index.equals(y.index)
     change.append(dict(**key,compared_to=old,previous=g,outcome=field,before=yes(x),after=yes(y),
         both=yes(x&y),gained=yes(~x&y),lost=yes(x&~y),neither=yes(~x&~y)))
 save(pd.DataFrame(outcome),'calibrated_screening')
 save(pd.DataFrame(change),'calibrated_changes')
 save(pd.DataFrame(goals),'calibrated_goals')

def main(cities):
 calibrations()
 rows=[];opportunities=[];strategies=[];pairs=[];scenarios=[];locations=[];inputs=[]
 pop=read('age_census').set_index('city')
 for city in cities:
  def get(label,**kwargs):return read(city+'_'+label,**kwargs)
  source=L/(city+'_directory.json')
  if not source.exists():source=V/(city+'_directory.json')
  census=jsonload(source);assert census['city']==city
  g=get('walk_geography').query("radius==720 and scenario=='walk'").set_index('group')
  smod=read('smod_codes').query("city==@city").groupby('group').weight.sum()
  for h in ['Rural','Town or semi-dense','Urban centre']:
   check(smod[h],g.loc[h,'weight'],.001)
   locations.append(dict(city=city,settlement=h,older=g.at[h,'weight'],share=100*g.at[h,'weight']/pop.at[city,'old'],
       with_option=g.at[h,'reached'],one=g.at[h,'one'],coverage=g.at[h,'coverage_pct'],single_if_covered=g.at[h,'single_pct']))
  baseline=get('rural_siting')
  ref=baseline.query("menu=='O'").set_index('rep')
  assert len(ref)==200 and ref.index.is_unique
  d=baseline.query('menu=="D"')
  assert d.n_reviewed.nunique()==d.openings.nunique()==d.n_candidates.nunique()==1
  all_d=len([h for h in g.index if str(h).isdigit()])
  row=dict(city=city,districts=all_d,older=pop.at[city,'old'],census_gap=pop.at[city,'old_deviation_pct'],
    displayed=census['expected'],recovered=census['collected'],located=census['located'],locations=census['distinct'],
    candidates=int(d.n_candidates.iloc[0]),reviews=int(d.n_reviewed.iloc[0]),openings=int(d.openings.iloc[0]),
    positive=yes(ref.positive_floor),older_rural=g.at['Rural','weight'],pct_rural=100*smod['Rural']/pop.at[city,'old'],
    rural=g.at['Rural','coverage_pct'],town=g.at['Town or semi-dense','coverage_pct'],urban=g.at['Urban centre','coverage_pct'],
    rural_dependence=g.at['Rural','single_pct'],urban_dependence=g.at['Urban centre','single_pct'],
    unserved=med(ref.denominator),max_total=med(ref.total_at_open_max),best_minimum=med(ref.rate_at_open_maximin),
    median_positive_rate=med(ref.loc[ref.positive_floor,'rate_required']))
  assert row['candidates']==(row['locations']+1)//2 and all_d>0
  rows.append(row)
  loss=get('transfer_losses')
  first=get('first_gain')
  inclusive=get('presence')
  frontier=get('rural_frontier')
  assert len(frontier)==1400 and frontier.complete.eq(True).all()
  wide=frontier.pivot(index='rep',columns='menu',values='rate')
  available=frontier.pivot(index='rep',columns='menu',values='success')
  assert available.O.all() and available.equals(wide.notna())
  assert (wide.max(axis=1)-wide.O<=3.e-6).all()
  all_at=available.all(axis=1)
  for k in RULES:
   for promise in ('district','rural'):
    refname='district_half' if promise=='district' else 'rural_half'
    ext=inclusive[(inclusive.menu==k)&(inclusive.promise==promise)].set_index('rep')
    f=first[(first.menu==k)&(first.promise==promise)].set_index('rep')
    a=loss[(loss.menu==k)&(loss.standard==refname)].set_index('rep')
    o=loss[(loss.menu=='O')&(loss.standard==refname)].set_index('rep')
    active=a[a.positive]
    if k in ('G','N','D','O'):
     assert len(ext)==len(f)==200
     assert ext.loc[active.index[active.robust.eq(True)],'robust'].all()
    if len(ext):
     assert (ext.initial==f.state.eq('included')).all()
     assert (ext.min_options==f.min_options).all()
     opportunities.append(dict(city=city,menu=k,promise=promise,included=yes(ext.initial),robust=yes(ext.robust),
       missed=int(ext.min_options.eq(0).sum()),one=int(ext.min_options.eq(1).sum()),
       options=med(ext.min_options),fewest=med(f.least_positive.dropna()),needed=med(f.joint_n.dropna()),
       over_cap=int(f.state.eq('opening cap').sum()),restorable=ext.required.count(),extra=med(ext.more.dropna())))
    b=active.initial.eq(True);v=active.robust.eq(True)
    generic=o.loc[active.index].robust.eq(True)
    assert (generic|~v).all()
    strategies.append(dict(city=city,menu=k,promise=promise,positive=len(active),initial=yes(b),robust=yes(v),
        fragile=yes(b&~v),rejected=yes(~b),fragile_list=yes(b&~v&generic),fragile_supply=yes(b&~v&~generic)))
   a=loss[(loss.menu==k)&(loss.standard=='rural_quarter')&loss.positive]
   x=wide[k];possible=available[k]
   inputs.append(dict(city=city,menu=k,total_possible=yes(possible),median_rate=med(x[possible]),positive=yes(x>1.e-7),
             shared=yes(all_at),median_shared=med(x[all_at]),quarter_n=len(a),quarter_initial=yes(a.initial),quarter_robust=yes(a.robust)))
  for base,k in [('G','D'),('G','N'),('D','N'),('N','SN'),('RN','SN'),('SN','SD'),('D','SD')]:
   ok=available[base]&available[k];left=wide.loc[ok,base];right=wide.loc[ok,k];gap=right-left
   pairs.append(dict(city=city,before=base,after=k,paired=yes(ok),both_positive=yes((left>1e-7)&(right>1e-7)),
     neither_total=yes(~available[base]&~available[k]),before_total_only=yes(available[base]&~available[k]),
     after_total_only=yes(~available[base]&available[k]),rate_before=med(left),rate_after=med(right),median_change=med(gap),
     higher=yes(gap>3e-6),lower=yes(gap< -3e-6),tie=yes(gap.abs()<=3e-6)))
  for spec in SPECS:
   a=get(spec+'_siting')
   assert len(a)==800
   for k,b in a.groupby('menu'):
    z=b[b.positive_floor]
    scenarios.append(dict(city=city,scenario=spec,menu=k,draws=len(b),positive=len(z),joint=yes(z.joint),
       extra=yes(z.guarantee),max_rate=med(z.max_rate.dropna()),uncovered=med(b.denominator),
       target=med(z.rate_required),total=med(b.total_required),any_total=yes(b.max_total+3e-5>=b.total_required)))
  print(city,row['locations'],row['positive'],int(all_at.sum()))
 def store(frame,s):save(pd.DataFrame(frame),'municipal_'+s)
 for v,k in [(rows,'sample'),(opportunities,'presence'),(strategies,'agreements'),(inputs,'floors'),
          (pairs,'differences'),(scenarios,'scenarios'),(locations,'geographies')]:store(v,k)
if __name__=='__main__':main(sys.argv[1:] or list(META))
