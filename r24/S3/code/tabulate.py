"""Cross-check the public notices and tabulate the three paired municipal tests for S3."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
s2,result=map(Path,sys.argv[1:])
def csv(k,base=result):return pd.read_csv(base/(k+'.csv'))
def save(x,key):pd.DataFrame(x).to_csv(result/(key+'.csv'),index=False,float_format='%.12g')
def admin():
 d=csv('jiangxia',root/'data')
 assert len(d)==5 and d.visits.isna().sum()==1 and d.visits.sum()==18281
 assert d.loc[d.pilot.eq('W36'),'visits'].item()==815
 assert d.loc[(d.by_name==1),'visits'].sum()==113 and d.loc[d.either==1,'visits'].sum()==17356
 m=csv('matches',root/'data')
 a=csv('WEDZ_pilots',s2/'data').set_index('community')
 w=csv('wuhan_attendance',s2/'results').set_index('id')
 rows=[]
 for community,code in [('Ningkangyuan','W31'),('Putan','W32'),('Jinse Gangwan','W33'),('Hetou','W36'),('Meinanshan','W37')]:
  ids=m.query("code==@code and group_ok==1 and name==1 and site>=0").site
  if code in ['W31','W32','W33']:
   entry=a.loc[community];n=entry.matched_count;area='WEDZ';year=2025
   visits=w.loc[entry.matched.split(),'approved_visits'].sum() if n else None
   if n:assert int(visits)==entry.matched_total
  else:
   x=d[d.pilot==code];n=len(x);area='Jiangxia';year=2023
   visits=x.visits.sum() if n else None
  rows.append(dict(group=area,year=year,code=code,community=community,lines=n,visits=visits,register=ids.nunique()))
 u=pd.DataFrame(rows)
 assert u.lines.tolist()==[2,1,0,1,0] and u.register.tolist()==[1,1,0,0,1]
 assert u.visits.fillna(-1).tolist()==[11367,3551,-1,815,-1]
 save(rows,'notice_overlap')
def compare():
 assert csv('checks').rows.sum()==12800 and csv('rotation_checks').rows.sum()==53000
 c=csv('rotation_counts');q=csv('rotation_differences')
 assert len(q)==21200
 d=q[q.change!=0]
 assert len(d)==17 and set(d['mode'])=={'Reallocate'} and d.retained_priorities_only.sum()==16
 assert len(d[['city','rep']].drop_duplicates())==6
 assert not c.loc[c['mode']=='Keep','displaced'].sum()
 stats=[]
 for (city,goal,rule),z in c.groupby(['city','target','mode']):
  diff=z.scoped-z.base
  f=q[(q.city==city)&(q.target==goal)&(q['mode']==rule)]
  switched=f[f.change!=0]
  assert len(f)==z.partitions.sum() and len(switched)==z.switches.sum()
  stats.append(dict(city=city,target=goal,mode=rule,denom=len(f),cycles=len(z),
      base_low=z.base.min(),base_high=z.base.max(),first=z.scoped.iloc[0],lo=z.scoped.min(),hi=z.scoped.max(),
      min_change=diff.min(),max_change=diff.max(),change_sites=f.different_sites.gt(0).sum(),changes=len(switched),
      extra_hits_already_included=switched.retained_priorities_only.sum(),rep_count=switched.rep.nunique(),
      losses=z.removed.sum(),gains=z.added.sum(),nominee_displaced=z.displaced.sum()))
 save(stats,'rotation_summary')
 trace=q[(q.offset==0)&(q.change!=0)]
 assert set(zip(trace.city,trace.rep,trace.target))=={('Wuhan',91,'Local'),('Wuhan',179,'Local'),('Changsha',167,'Common')}
 assert (trace.wrong_in_scoped==trace.wrong_eligible).all()
 surv=csv('pivotal')
 assert surv.loc[surv.scenario=='Without 523','met'].item()==0 and surv.loc[surv.scenario=='Without 1','met'].item()==1
 assert surv.loc[surv.scenario=='Without 126','met'].item()==0 and surv.loc[surv.scenario=='Without 221','met'].item()==0
 x=surv[surv.scenario.isin(['Scoped','Unscoped'])].copy()
 x['gap']=x.constrained_total-x.total_goal
 x['rural_gap']=x.rural_union-x.rural_goal
 assert x[x.city=='Wuhan'].gap.round().tolist()==[-79,232,62,-564]
 assert x[x.city=='Changsha'].rural_gap.round().tolist()==[-47,7]
 save(x[['city','rep','scenario','gap','rural_gap','met']],'margins')
 if __name__=='__main__':print('All administrative links, tests and contrasts checked.')
admin();compare()
