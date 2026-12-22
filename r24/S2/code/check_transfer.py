"""Reconstruct all municipal refusal tests independently from the released profiles."""
from common import *
from check_portable import verify,decode,close
from independent_bound import one
import sys,time
def run(city):
 stem=city+'_transfer'
 data=read(stem+'_losses')
 assert not data.duplicated(['rep','menu','standard']).any() and len(data)==4200
 p=R/(stem+'_alternatives.csv')
 proofs={} if not p.exists() else {key:list(a.itertuples()) for key,a in read(p.stem,dtype={'sites':str}).groupby(['rep','standard','menu'])}
 mappings={'rural_half':(.50,True),'rural_quarter':(.25,True),'district_half':(.50,False)}
 menus=['O','G','D','N','SN','SD','RN']
 controls=read(city+'_rural_controls',dtype={'combined':str,'selected':str}).query('total_fraction==.9').set_index(['rep','menu','floor_fraction'])
 reserves=read(city+'_rural_reserve',dtype={'three_plan':str,'selected':str}).query('total_fraction==.9').set_index(['rep','menu','floor_fraction'])
 full=read(city+'_rural_frontier',dtype={'selected':str}).set_index(['rep','menu'])
 cases=[];certificates=[];t0=time.monotonic()
 def runrep(rep,choices,A,weights,den,target,B,output,attained):
  for tag,(m,third) in mappings.items():
   r=target.rate_at_open_maximin*m;T=.90*target.total_at_open_max
   goal=den[:-2 if third else -3]*r/100
   benefit=weights[:,:-2 if third else -3]
   outcome=np.column_stack((benefit,weights[:,-3:].sum(1)))
   thresholds=np.r_[goal,T]
   info={q.menu:q for q in data[(data.rep==rep)&(data.standard==tag)].itertuples()}
   worst=info['O']
   comparable=r>1.e-8
   for k in menus:
    a=info[k];key=dict(rep=rep,menu=k,standard=tag)
    plans=proofs.get((rep,tag,k),[])
    assert a.city==city and a.quota==len(choices[k]) and a.openings==B and a.plans==len(plans)
    assert a.positive==comparable
    close(r,a.rate,3.e-7);close(T,a.target)
    if not comparable:
     assert a.state=='zero floor' and not plans and pd.isna(a.initial) and pd.isna(a.robust)
     continue
    assert pd.notna(a.initial) and pd.notna(a.robust)
    group=set(choices[k])
    if k!='RN':
     b=(reserves if k in ('SN','SD') else controls).loc[rep,k,m]
     assert a.initial==(b.three if third else b.two)
    if a.initial:assert worst.initial
    if a.robust:assert a.initial and worst.robust
    common=set(group)
    for j,plan in enumerate(plans):
     reached=attained(plan.sites,k,B,T,r,third)
     close(reached.total,plan.gain)
     close(reached.district,plan.district,3.e-7);close(reached.sub,plan.rural,3.e-7)
     assert plan.step==j
     common &= set(decode(plan.sites))
    if a.robust:assert not common and a.state=='survives'
    elif a.state=='same as open':
     assert not worst.robust and a.absent==worst.absent and a.absent in group
     b=full.loc[rep,k]
     if k=='RN':
      assert b.success
      if third:assert b.rate+2.e-6>=r
      if plans:
       assert not third and len(plans)==1 and a.absent in common
      else:attained(b.selected,k,B,T,r,third)
     else:
      b=(reserves if k in ('SN','SD') else controls).loc[rep,k,m]
      claim=(b.three_plan if k in ('SN','SD') else b.combined) if third else b.selected
      attained(claim,k,B,T,r,third)
    else:
     if a.initial:
      assert a.absent in common and a.state in ('ceiling','infeasible') and plans
      group.remove(int(a.absent))
     else:
      assert not plans and a.state=='initial failure' and pd.isna(a.absent)
     try:how,upper=one(A,group,outcome,thresholds,B)
     except Exception:
      print('Inspect',city,key,a);raise
     certificates.append(dict(**key,initial=a.initial,absence=a.absent,check=how,bound=upper))
    cases.append(dict(**key,losses=a.quota if a.robust else (1 if a.initial else 0),plans=len(plans)))
  if rep%20==0:print(city,rep,len(certificates),len(cases),round(time.monotonic()-t0,2),flush=True)
 verify(city,'rural',callback=runrep)
 assert len(cases)==data.positive.sum() and sum(f['plans'] for f in cases)==sum(map(len,proofs.values()))
 stats={'complete':len(data),'positive':len(cases),'negative_checks':len(certificates),
        'reply_witnesses':sum(f['plans'] for f in cases),'single_losses_certified':sum(f['losses'] for f in cases)}
 if certificates:
  z=pd.DataFrame(certificates);save(z,stem+'_certificates');print(z.check.value_counts().to_dict())
 else:
  assert not data.positive.any() or data[data.positive].robust.all()
 dump(stats,V/(city+'_replies.json'));print(stats)
 val=data[data.positive].copy()
 out=[]
 for tag in mappings:
  block=val[val.standard==tag].set_index(['rep','menu'])
  for k in menus:
   counts={v:0 for v in ['feasible','robust','initial_fail','fragile_pool','fragile_list']}
   for rep in sorted(set(block.index.get_level_values('rep'))):
    row=block.loc[rep,k];pool=block.loc[rep,'O']
    if not row.initial:counts['initial_fail']+=1
    elif row.robust:counts['robust']+=1
    elif pool.robust:counts['fragile_list']+=1
    else:counts['fragile_pool']+=1
    if row.initial:counts['feasible']+=1
   assert counts['feasible']==counts['robust']+counts['fragile_list']+counts['fragile_pool']
   out.append(dict(city=city,standard=tag,menu=k,positive=len(block)//7,**counts))
 save(pd.DataFrame(out),stem+'_summary')
if __name__=='__main__':
 for city in sys.argv[1:]:run(city)
