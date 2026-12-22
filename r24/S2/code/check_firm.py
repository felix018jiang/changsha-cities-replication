"""Unaggregated audit of conditional invitation edits and unavoidable sites."""
from common import *
from check_minimum import certify
from check_settlement import ids,check
import time
def run():
 a=read('firm_edits',dtype={'secure':str,'reviewed':str,'losses':str})
 b=read('firm_plans',dtype={'chosen':str})
 plans={k:g for k,g in b.groupby(['rep','promise'])}
 refusal=read('refusal_events').query("menu=='open'")
 mandatory={k:set(g.loss) for k,g in refusal.groupby(['rep','promise'])}
 assert len(a)==len(plans)==len(mandatory)==159 and sum(a.plans)==len(b)
 assert set(plans)==set(mandatory)==set(zip(a.rep,a.promise))
 before=read('withdrawal_cases',dtype={'indispensable_ids':str}).query("menu=='nominated'").set_index(['rep','promise'])
 clock=time.monotonic();rows=[]
 def visit(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
  old=lists['nominated']
  for r in a[a.rep==rep].itertuples():
   k=rep,r.promise
   c=before.loc[k]
   hard=mandatory[k]
   assert c.feasible==r.feasible and c.positive and not c.robust
   if c.feasible:
    assert c.indispensable==r.prior_essential and hard<=set(ids(c.indispensable_ids))
    assert (r.minimum==0)==(len(hard)==c.indispensable)
   else:assert pd.isna(r.prior_essential) and r.minimum>0
   assert set(ids(r.secure))==hard and len(hard)==r.unavoidable
   assert r.missing==len(hard-old)
   revised=set(ids(r.reviewed))
   assert revised<=set(pool) and len(revised)==len(old)==quota
   assert len(revised-old)==r.minimum>=r.missing
   w=plans[k]
   assert len(w)==r.plans and w['index'].tolist()==list(range(len(w)))
   inter=revised.copy();union=set()
   extra=rural if r.promise=='rural' else None
   for decision in w.chosen:
    chosen=set(ids(decision))
    sel,total,rate=actual(decision,revised)
    if extra is not None:rate=min(rate,100*rural[sel].sum()/rural[ind].sum())
    assert total>=T-3.e-5 and rate>=floor-2.e-7
    inter&=chosen;union|=chosen
   assert hard==inter and union-old==revised-old
   # Distinguish the lower bound on agreements from the lower bound on edits.
   selected=ids(r.losses)
   assert set(selected)<=set(pool)-hard|{-1}
   if r.minimum==0:
    assert not selected
    mode='zero';lower=dual=0.
   else:
    assert selected
    mode,lower,dual=certify(pool,old,foot,ind,home,p,den,extra,T,floor,selected,r.minimum)
    assert dual>r.minimum-1+1e-5 and dual<=r.minimum+2e-5
   rows.append(dict(rep=rep,promise=r.promise,unavoidable=len(inter),tested=len(revised-hard),minimum=len(revised-old),
                    required=len(selected),method=mode,lp=lower,bound=dual))
   if len(rows)%10==0:
    print(len(rows),round(time.monotonic()-clock,2),flush=True)
 check(visit)
 assert len(rows)==len(a)
 z=pd.DataFrame(rows)
 save(z,'firm_checks')
 print(z.groupby(['promise','method']).minimum.agg(['size','median','max']).to_string())
 print('Certified',len(z),'lists and',len(b),'portfolios')
if __name__=='__main__':run()
