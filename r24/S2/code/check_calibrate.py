"""Recover both admission and response portfolios on disaggregated published rows."""
from common import *
from check_stability import matrix
from check_portable import decode,close
from independent_bound import one
from collections import Counter
from time import monotonic
import sys
def use_blocks(assign,pool,k,score):
 rank=lambda a:sorted(a,key=lambda j:(-score[j],j))
 groups=[(i,set(b)&pool) for i,b in enumerate(assign)]
 allsets=sorted([(i,b) for i,b in groups if b],key=lambda ib:(-max(score[j] for j in ib[1]),ib[0]))
 allowed=set()
 for i,b in allsets:
  allowed.update(rank(b-allowed)[:k-len(allowed)])
  if len(allowed)>=k:break
 assert len(allowed)==k
 return allowed
def nominations(quotas,pool,k,values,score):
 need=k*quotas
 counts=need//sum(quotas)
 order=sorted(range(len(quotas)),key=lambda j:(-(need[j]%sum(quotas)),j))
 counts[order[:k-counts.sum()]]+=1
 allowed=set()
 for a,v in zip(counts,values.T):
  allowed.update(j for j in sorted(pool,key=lambda j:(-v[j],j))[:a] if v[j]>0)
 allowed.update(sorted(pool-allowed,key=lambda j:(-score[j],j))[:k-len(allowed)])
 assert len(allowed)==k
 return allowed
def check(label,sample=0):
 assert label in ('Z','M')
 start=monotonic();src=OLD/'data'
 ref='matched' if label=='Z' else 'all_meal'
 G=read('targets',src)
 eligible=read('registry_720',src,dtype={'foot':str,'air':str},keep_default_na=False)
 meal=eligible.meal.values.astype(bool)
 ok=~meal
 if label=='Z':ok&=(eligible[['care','day','park']].sum(axis=1).values==0)
 cover=matrix(eligible.foot,566)
 air=matrix(eligible.air,566)
 grp=read('areas',src).set_index('circle').loc[eligible.circle,'district'].map(G.district.tolist().index).values
 district=grp[:,None]==np.arange(7)[None,:]
 rural=read('smod_weights',D)
 np.testing.assert_allclose(rural.weight,eligible.weight,rtol=0,atol=2.e-6)
 blocks=read('buffers_720',src,dtype={'candidates':str})
 inside=[decode(a) for a in blocks.candidates]
 sq=read('historical_grid',D)
 squares=[a.column.values for _,a in sq.groupby('square')]
 quarters=read('strata',src)
 rng=np.random.default_rng(20261213)
 def load(stem,fields):
  if sample:
   return read(label+stem+'_partial',L,dtype=fields).query('rep<=@sample')
  return read(label+stem,dtype=fields)
 ceiling=load('_ceilings',{'attain_total':str,'attain_rate':str}).set_index('rep')
 sequence=load('_sequence',{'review':str})
 replies=load('_responses',{'sites':str})
 solves={k:list(h.itertuples()) for k,h in replies.groupby(['rep','form','menu'])}
 original=read('extensions',OLD/'results').query("series==@ref and menu=='open'").set_index('rep')
 record=Counter();cert=[]
 for rep,part in sequence.groupby('rep'):
  if sample:print('sample',rep,round(monotonic()-start,2),flush=True)
  pool=set()
  for _,d in quarters.groupby(quarters.stratum.replace('Outside','outside'),sort=True):
   pool.update(rng.choice(d.index,d.field_group.sum(),replace=False))
  assert len(pool)==284
  active=np.ones(566,int);active[list(pool)]=0
  unserved=ok&(cover@active==0)
  weight=eligible.weight.values*unserved
  by=district*weight[:,None]
  plus=np.column_stack([by,rural.rural.values*unserved])
  score=air.T@weight
  values=air.T@by
  q=ceiling.loc[rep]
  b=original.loc[rep]
  close(q.old_total,b.required_total);close(q.old_rate,b.required_rate);assert q.old_count==b.paired_reviews
  expected={'O':pool}
  for k,s in [(155,'155'),(q.old_count,'')]:
   expected['D'+s]=set(sorted(pool,key=lambda j:(-score[j],j))[:k])
   expected['N'+s]=nominations(G.meal_site_target.values,pool,k,values,score)
   expected['G'+s]=use_blocks(inside,pool,k,score)
  expected['E155']=nominations(np.ones(7,dtype=int),pool,155,values,score)
  expected['Q155']=use_blocks(squares,pool,155,score)
  def gain(s,m):
   return m[(cover[:,sorted(s)].getnnz(axis=1)>0)].sum(axis=0)
  direct=decode(q.attain_total);fair=decode(q.attain_rate)
  for v in (direct,fair):assert set(v)<=pool and len(v)<=46
  close(gain(direct,weight),q.total);close((100*gain(fair,by)/by.sum(0)).min(),q.rate,3e-7)
  close((100*gain(pool,by)/by.sum(0)).min(),q.ceiling,3e-7)
  for name,weights,goal in [('max_total',weight[:,None],np.array([q.total+1.e-4])),
     ('max_rate',np.column_stack([by,weight]),np.r_[(q.rate+1.e-6)*by.sum(0)/100,0.])]:
   if name=='max_rate' and label=='M':
    from component_bound import fixed_cut
    how,upper=fixed_cut(cover,pool,by,q.rate+1.e-6,46)
   else:
    how,upper=one(cover,pool,weights,goal,46)
   if sample:print('bound',name,how,round(monotonic()-start,3),flush=True)
   record[name+' '+how]+=1
   cert.append(dict(rep=rep,form=name,menu='O',step=0,absent=None,method=how,bound=upper))
  for row in part.itertuples():
   key=rep,row.form,row.menu
   choices=set(decode(row.review))
   assert expected[row.menu]==choices and row.n_review==len(choices),(key,expected[row.menu]^choices)
   close(row.target,q.old_total if row.form=='floor' else .9*q.total)
   close(row.rate,q.old_rate if row.form=='total' else .5*q.rate,3.e-7)
   assert row.positive==(row.rate>1.e-7) and row.original_positive==(q.old_rate>1.e-7)
   group=plus if row.form=='rural' else by
   mass=np.column_stack([group,weight])
   requests=np.r_[row.rate*group.sum(0)/100.,row.target]
   common=choices.copy();successful=False
   assert len(solves[key])==row.records
   for j,option in enumerate(solves[key]):
    assert j==option.step and (j==0)==pd.isna(option.absent)
    lost=set() if j==0 else {int(option.absent)}
    assert lost<=common
    chosen=set(decode(option.sites))
    assert chosen<=choices-lost and len(chosen)<=46
    if option.status=='joint':
     obtained=gain(chosen,mass)
     assert np.all(obtained+3.e-5>=requests)
     close(obtained[-1],option.total);close((obtained[:-1]*100/group.sum(0)).min(),option.rate,3.e-7)
     successful=True;common&=chosen;record['valid_plans']+=1
    else:
     assert j==row.records-1
     if sample:print('test',key,round(monotonic()-start,3),flush=True)
     why,bound=one(cover,choices-lost,mass,requests,46)
     record[why]+=1
     cert.append(dict(rep=rep,form=row.form,menu=row.menu,step=j,absent=option.absent,method=why,bound=bound))
   assert row.initial==successful and row.robust==(not common)
   assert (option.status=='joint')==row.robust
   if successful and not row.robust:assert row.decisive==option.absent
   record['lists']+=1
  if rep%20==0:print(label,rep,len(cert),round(monotonic()-start,2),flush=True)
 if sample:
  assert record['lists']==26*sample
  print(dict(record));return
 assert record['lists']==len(sequence)==5200 and sequence.records.sum()==len(replies)
 save(pd.DataFrame(cert),label+'_calibration_checks')
 dump(dict(record),V/(label+'_calibration.json'))
 print(label,dict(record))
if __name__=='__main__':
 if '--sample' in sys.argv:check(sys.argv[1],int(sys.argv[-1]))
 else:
  for label in sys.argv[1:] or ['Z','M']:check(label)
