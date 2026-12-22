"""Hold the historical footprint fixed while moving to common municipal standards."""
from common import *
from withdrawals import ids,encode,data,context,splits,menus,groups,meet,BUDGET,TOL
from design import circle,reserve
from equity import maximin
from time import monotonic
import sys

def alternatives(c,squares):
 standard=menus(c,c.cap)
 fixed=menus(c,155)
 out={'O':c.all}
 for prefix,m in [('',standard),('155',fixed)]:
  for name,k in [('grouped','G'),('nominated','N'),('addresses','D')]:
   out[k+prefix]=m[name]
 out['E155']=reserve(c,155,np.ones(7,int))[0]
 membership=squares[:,c.held]
 score=np.where(membership,c.score,-1.).max(1)
 out['Q155']=circle(score,membership,155,c.score)[0]
 assert out['Q155'].sum()==155
 return out

def full_rate(c,H,den,y,label):
 if label=='Z':
  upper,rate,atmin=maximin(c.model,H,den,c.all,BUDGET,incumbent=y)
  status,cvr,rt,choice=meet(c,c.all,H,den,0,rate)
  assert status=='joint' and abs(cvr-atmin)<TOL and rt+1.e-7>=rate
  return upper,rate,choice
 from optimizer import Problem
 from types import SimpleNamespace
 # The municipal formulation can substitute exact district contribution curves
 # for those connected components serving one district only.
 w=c.model.group(c.w)
 mass=np.column_stack([*[c.model.group(col) for col in H],w*.0,w*.0,w])
 info=SimpleNamespace(menus={'O':np.flatnonzero(c.all)},B=BUDGET,mat=c.model.hit.astype(bool),
             mass=mass,den=np.r_[den,0.,0.,sum(den)],candidates=np.flatnonzero(c.held))
 p=Problem(info,'O')
 v=p.solve('rate')
 h=c.model.reach(np.flatnonzero(np.isin(info.candidates,list(ids(v.sites)))))
 assert abs((100*H[:,h].sum(1)/den).min()-v.rate)<1.e-7
 return p.rate,v.rate,v.sites
def run(label,limit=200,resume=False):
 assert label in ('Z','M')
 tag={'Z':'matched','M':'all_meal'}[label]
 x=data();rural=read('smod_weights',D).rural.to_numpy()
 sq=read('historical_grid',D)
 assert np.array_equal(sq.column,np.arange(566))
 squares=np.arange(1+sq.square.max())[:,None]==sq.square.to_numpy()
 t=monotonic()
 base=read('extensions',OLD/'results',dtype={'site_columns':str}).query("series==@tag and menu=='open'").set_index('rep')
 facts=[];captures=[];ceilings=[]
 if resume:
  def fetch(stem,dtypes):
   return read(label+'_'+stem+'_partial',L,dtype=dtypes).to_dict('records')
  facts=fetch('sequence',{'review':str})
  captures=fetch('responses',{'sites':str})
  ceilings=fetch('ceilings',{'attain_total':str,'attain_rate':str})
  assert len(ceilings)*26==len(facts) and len(captures)==sum(r['records'] for r in facts)
 begin=1+len(ceilings)
 def record(where,ext):
  save(pd.DataFrame(ceilings),label+'_ceilings'+ext,where)
  save(pd.DataFrame(facts),label+'_sequence'+ext,where)
  save(pd.DataFrame(captures),label+'_responses'+ext,where)
 for rep,held in splits():
  if rep<begin:continue
  if rep>limit:break
  c=context(x,held,limit=0 if label=='Z' else 3)
  group,den=groups(c)
  cols=np.flatnonzero(held)
  q=base.loc[rep]
  j0,y,total=c.model.solve(BUDGET,c.all)
  upper,rate,choice=full_rate(c,group,den,y,label)
  assert rate>=q.required_rate-2e-7 and total+TOL>=q.required_total
  ceilings.append(dict(rep=rep,population=label,old_total=q.required_total,old_rate=q.required_rate,
                      old_count=c.cap,total=total,rate=rate,ceiling=upper,attain_total=encode(cols[j0]),attain_rate=choice))
  use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
  expanded=np.vstack([group,rural[use]])
  both=np.r_[den,rural[c.z>0].sum()]
  assert np.all(both>0)
  variants=alternatives(c,squares)
  history={}
  for form,T,r,H,W,keys in [
       ('total',.9*total,q.required_rate,group,den,('O','G','D','N')),
       ('floor',q.required_total,.5*rate,group,den,('O','G','D','N')),
       ('common',.9*total,.5*rate,group,den,variants),
       ('rural',.9*total,.5*rate,expanded,both,variants)]:
   floors=list(zip(H,r*W/100.))+[(c.w,T)]
   for k in keys:
    mask=variants[k];allowed=set(cols[mask])
    key=dict(rep=rep,population=label,form=form,menu=k)
    front=len(captures);common=allowed.copy()
    valid=False
    def log(absent,status,y,f,choice):
     nonlocal valid,common
     if status=='joint':
      selected=ids(choice)
      assert selected<=allowed and absent not in selected and len(selected)<=BUDGET and selected
      assert y+TOL>=T and f+2.e-7>=r
      assert common-selected
      common&=selected;valid=True
     captures.append(dict(**key,step=len(captures)-front,absent=absent,status=status,total=y,rate=f,sites=choice))
    log(None,*meet(c,mask,H,W,T,r))
    lost=None
    if valid:
     unique=(c.model.a.T @ (c.w*(np.diff(c.model.a.indptr)==1)))
     weight=dict(zip(cols,unique))
     while common:
      j=max(common,key=lambda w:(weight[w],-w))
      room=mask&(cols!=j)
      cost=np.isin(cols,list(common)).astype(float)
      try:
       js,hit,best=c.model.solve(BUDGET,room,floor=floors,minimum=True,site_cost=cost)
       log(j,'joint',c.w[hit].sum(),(100*H[:,hit].sum(1)/W).min(),encode(cols[js]))
      except RuntimeError as e:
       if 'infeasible' not in str(e).lower():raise
       state,y,f,choice=meet(c,room,H,W,T,r)
       log(j,state,y,f,choice)
       if state!='joint':
        lost=j
        break
    robust=valid and lost is None
    assert (not common)==robust
    if k!='O':
     assert not valid or history[form,'O'][0]
     assert not robust or history[form,'O'][1]
    if form=='rural':
     assert not valid or history['common',k][0]
     assert not robust or history['common',k][1]
    history[form,k]=valid,robust
    facts.append(dict(**key,original_positive=q.required_rate>1.e-7,positive=r>1.e-7,target=T,rate=r,
                      n_review=len(allowed),review=encode(allowed),initial=valid,robust=robust,decisive=lost,records=len(captures)-front))
  if rep%5==0:
   record(L,'_partial')
   print(label,rep,len(facts),len(captures),round(monotonic()-t,2),flush=True)
 if limit<200:return
 record(R,'')
 table=pd.DataFrame(facts)
 assert len(table)==5200 and not table.duplicated(['rep','form','menu']).any()
 agg=table.groupby(['form','menu','original_positive','positive']).agg(n=('rep','size'),initial=('initial','sum'),robust=('robust','sum')).reset_index()
 save(agg,label+'_calibration')
 print(agg[agg.original_positive].to_string(index=False))
if __name__=='__main__':
 for label in [a for a in sys.argv[1:] if a!='--resume'] or ['Z','M']:run(label,resume='--resume' in sys.argv)
