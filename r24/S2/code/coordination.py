"""Two counts of effort at each first feasible review length."""
from common import *
import sys
def run(city):
 units=read('coordination_units',D).query('city==@city').sort_values('site')
 code=units.unit.to_numpy()
 missing=units.district_only.to_numpy()
 depth=read(city+'_depth',dtype={'order_code':str})
 assert not depth.duplicated(['rep','goal','menu']).any()
 groups={'as_recorded':code}
 if missing.any():groups['distinct']=np.where(missing,len(units)+np.arange(len(units)),code)
 out=[];summary=[]
 for treatment,unit in groups.items():
  copy=depth.copy()
  copy['places']=[len(np.unique(unit[np.fromstring(p.order_code,sep=' ',dtype=int)[:p.first]])) for p in depth.itertuples()]
  base=copy[copy.menu=='D'][['rep','goal','first','places','openings']].rename(columns={'first':'individual','places':'places_d'})
  t=copy[copy.menu!='D'].merge(base,on=['rep','goal','openings'],validate='m:1')
  assert len(t)==len(depth)-len(base)
  t=t[['city','rep','goal','menu','first','places','individual','places_d','openings','increase']].copy()
  t['treatment']=treatment
  t['budget']=np.where(t.increase.gt(0),'added','original')
  x=t['first']-t.individual;y=t.places-t.places_d
  t['delta_sites']=x;t['delta_places']=y
  t['comparison']=np.select([(x>=0)&(y>=0)&(x+y>0),(x<=0)&(y<=0)&(x+y<0),(x>0)&(y<0),(x<0)&(y>0)],
    ['individual dominates','alternative dominates','more sites fewer areas','fewer sites more areas'],default='same')
  t['tie_ratio']=-x/y.where(x*y<0)
  for k in (0,1,5):t['difference_'+str(k)]=x+k*y
  out.append(t)
  for (goal,budget,menu),r in t.groupby(['goal','budget','menu']):
   counts=r.comparison.value_counts()
   q=r[r.comparison=='more sites fewer areas']
   line=dict(city=city,treatment=treatment,goal=goal,budget=budget,menu=menu,n=len(r),
    individual=r.individual.median(),alternative=r['first'].median(),places_d=r.places_d.median(),places=r.places.median(),
    more_sites=r.delta_sites.gt(0).sum(),d_better=counts.get('individual dominates',0),
    alt_better=counts.get('alternative dominates',0),equal=counts.get('same',0),
    save_places=len(q),save_sites=counts.get('fewer sites more areas',0),
    median_ratio=q.tie_ratio.median() if len(q) else np.nan)
   for k in (0,1,5):
    vals=r['difference_'+str(k)]
    line['more_'+str(k)]=(vals>0).sum();line['less_'+str(k)]=(vals<0).sum()
   summary.append(line)
 save(pd.concat(out,ignore_index=True),city+'_contact_cases')
 save(pd.DataFrame(summary),city+'_contact_summary')
 print(city,len(depth),'prefixes',len(summary),'comparisons')
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
