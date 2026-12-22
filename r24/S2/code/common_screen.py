"""Hold geography and priorities fixed in the guideline comparison and vary the targets."""
from common import *
from withdrawals import data,context,splits,groups,meet,BUDGET
def run():
 x=data()
 counts=read('Circles_market_population')
 records=[]
 for group in ['Z','M']:
  full=read(group+'_ceilings').set_index('rep')
  benchmark=read(group+'_sequence').query('form=="common" and menu=="O"').set_index('rep')
  for rep,h in splits():
   if not rep:continue
   c=context(x,h,limit=0 if group=='Z' else 3)
   mat,demand=groups(c)
   y=full.loc[rep]
   low=.5*y.rate
   total=.9*y.total
   possible=benchmark.loc[rep].initial
   for method in ['walk','direct']:
    admissible=counts[method].values[h]>=800.
    for criterion,r in [('total',0.),('both',low)]:
     state,n,t,chosen=meet(c,admissible,mat,demand,total,r)
     passed=state=='joint'
     if criterion=='both':assert not passed or possible
     records.append(dict(population=group,rep=rep,method=method,criterion=criterion,
       n=admissible.sum(),required=total,minimum=r,old_positive=y.old_rate>1e-7,positive=bool(benchmark.loc[rep].positive),
       original=bool(possible) if criterion=='both' else True,passed=passed,selected=chosen if passed else '',status=state))
 out=pd.DataFrame(records)
 assert len(out)==1600
 save(out,'common_population')
 tab=out[out.positive].groupby(['population','method','criterion']).agg(group_n=('rep','size'),before=('original','sum'),after=('passed','sum')).reset_index()
 print(tab.to_string(index=False))
 save(tab,'common_population_summary')
if __name__=='__main__':run()
