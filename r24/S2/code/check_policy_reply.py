"""Independent reply and impossibility checks for each alternative population and walk definition."""
from common import *
from check_portable import decode,verify,close
from independent_bound import one
from upper_integer import solve
import time,sys
def run(city,spec='rural960'):
 stem=city+('_policy_' if spec=='rural960' else '_'+spec+'_refusal_')
 losses=read(stem+'losses',dtype={'list_code':str}).set_index(['rep','menu'])
 ref=read(city+'_'+spec+'_siting').set_index(['rep','menu'])
 old=read(city+'_transfer_losses').query("standard=='rural_half'").set_index(['rep','menu'])
 assert losses.index.is_unique and len(losses)==1400 and losses.index.sort_values().equals(old.index.sort_values())
 path=R/(stem+'replies.csv')
 plans={} if not path.exists() else {key:list(d.itertuples()) for key,d in read(path.stem,dtype={'selection':str}).groupby(['rep','menu'])}
 rules=['G','D','N','O','SD','SN','RN']
 cert=[];proofs=[];start=time.monotonic()
 def visit(rep,choices,A,w,den,target,B,output,attained):
  T=target.total_required;r=target.rate_required
  benefits=np.column_stack([w[:,:-2],w[:,-3:].sum(1)])
  threshold=np.r_[den[:-2]*r/100,T]
  nominal=int(np.floor(len(choices['G'])*den[-3]/sum(den[-3:])+.5))
  for k in rules:
   row=losses.loc[rep,k]
   assert row.city==city and row.openings==B and set(decode(row.list_code))==choices[k]
   assert row.nominal==nominal and 0<=row.reserved<=nominal
   q=plans.get((rep,k),[])
   assert row.plans==len(q)
   close(row.target,T);close(row.rate,r,3.e-7)
   assert row.positive==target.positive_floor==(r>1.e-8)
   if not target.positive_floor:
    assert not q and row.status=='zero reference' and pd.isna(row.initial) and pd.isna(row.robust)
    continue
   assert pd.notna(row.initial) and pd.notna(row.robust)
   if k in ['G','D','N','O']:assert ref.loc[rep,k].guarantee==row.initial
   assert bool(row.initial)==bool(len(q))
   if row.initial:assert losses.loc[rep,'O'].initial
   if row.robust:assert losses.loc[rep,'O'].robust and row.initial
   group=set(choices[k]);common=set(group)
   for j,v in enumerate(q):
    x=attained(v.selection,k,B,T,r,True)
    assert v.city==city and j==v.step
    close(v.total,x.total);close(v.district,x.district,3.e-7);close(v.rural,x.sub,3.e-7)
    common &= set(decode(v.selection))
   if row.robust:assert not common and row.status=='survives' and pd.isna(row.missing)
   else:
    if row.initial:
     assert row.missing in common and row.status in ('ceiling','infeasible')
     group.remove(int(row.missing))
    else:assert pd.isna(row.missing) and row.status=='initial failure'
    try:method,upper=one(A,group,benefits,threshold,B,seconds=25.)
    except RuntimeError:method,upper=solve(A,group,benefits,threshold,B,seconds=100.)
    cert.append(dict(city=city,rep=rep,menu=k,initial=row.initial,missing=row.missing,method=method,bound=upper))
   proofs.append(dict(rep=rep,menu=k,replies=len(q),tests=len(choices[k]) if row.robust else int(row.initial)))
  if rep%40==0:print(city,rep,len(cert),len(proofs),round(time.monotonic()-start,2),flush=True)
 verify(city,spec,callback=visit)
 assert len(proofs)==losses.positive.sum() and sum(q['replies'] for q in proofs)==sum(map(len,plans.values()))
 assert len(cert)==sum(not q.robust for q in losses[losses.positive].itertuples())
 if cert:save(pd.DataFrame(cert),stem+'certificates')
 summary=[]
 for k in rules:
  x=old.xs(k,level='menu');y=losses.xs(k,level='menu')
  assert x.index.equals(y.index)
  pair=x.positive&y.positive
  val=dict(city=city,menu=k,paired=pair.sum(),old_positive=x.positive.sum(),new_positive=y.positive.sum())
  for f in ['initial','robust']:
   a=x[f].eq(True);b=y[f].eq(True)
   val.update({'old_'+f:a.sum(),'new_'+f:b.sum(),'gained_'+f:(pair&~a&b).sum(),'lost_'+f:(pair&a&~b).sum(),
       'kept_'+f:(pair&a&b).sum()})
  if spec=='zonedraw':
   for field in list(val):
    if field=='paired' or field.startswith(('gained_','lost_','kept_')):val[field]=None
  summary.append(val)
 save(pd.DataFrame(summary),stem+'summary')
 dump(dict(city=city,replies=sum(q['replies'] for q in proofs),positive=len(proofs),negative=len(cert),
       losses_certified=sum(q['tests'] for q in proofs)),V/(city+('_long' if spec=='rural960' else '_'+spec)+'_replies.json'))
 print(pd.DataFrame(summary)[['menu','paired','old_initial','new_initial','old_robust','new_robust']].to_string(index=False))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('city',nargs='+');p.add_argument('--spec',default='rural960')
 args=p.parse_args()
 for city in args.city:run(city,args.spec)
