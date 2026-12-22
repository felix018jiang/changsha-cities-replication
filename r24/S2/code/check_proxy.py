"""Directly reconstruct the expanded baseline and certify both benchmarks and each list.
Use residual weights on unsplit access rows, independent of the split used in optimisation.
"""
from common import *
from check_stability import matrix
from check_portable import decode,close
from check_calibrate import use_blocks,nominations
from independent_bound import one
from time import monotonic

def run():
 src=OLD/'data'
 d=read('registry_720',src,dtype={'foot':str,'air':str},keep_default_na=False)
 routes=matrix(d.foot,566);direct=matrix(d.air,566)
 w=read('proxy_profile',D);p=d.weight.values
 np.testing.assert_allclose(p,w.weight.values,rtol=0,atol=1.e-7)
 np.testing.assert_allclose(read('smod_weights',D).rural,w.rural,rtol=0,atol=1.e-7)
 assert np.all(w.extra6<=w.extra14)&np.all(w.extra14<=w.weight)&np.all(w.rural_extra6<=w.rural_extra14)
 assert np.all(w.rural_extra14<=w.rural)&np.all(w.rural_extra14<=w.extra14)
 assert not d.meal.any()
 z=read('areas',src).set_index('circle')
 t=read('targets',src)
 home=z.loc[d.circle,'district'].map(t.district.tolist().index).to_numpy()
 loc=z.index.get_indexer(d.circle)
 ordinary=~d[['care','day','park']].astype(bool).any(axis=1).to_numpy()
 mass=lambda v:np.bincount(loc,weights=v,minlength=400)
 masspop=mass(p)
 good=(masspop==0)|np.logical_and.reduce([mass(p*d[col])>0 for col in ('care','day','park')])
 tables=read('recruitment_groups',D,dtype={'members':str},keep_default_na=False)
 sets={k:[set(decode(r)) for r in g.members] for k,g in tables.groupby('mode')}
 near=sets['shared']
 assert near==[set(decode(v)) for v in read('buffers_720',src,dtype={'candidates':str}).candidates]
 s=read('strata',src)
 b=read('proxy_benchmarks').set_index(['proxies','rep'])
 v=read('proxy_plans',dtype={'pair':str,'triple':str})
 assert len(b)==402 and b.index.is_unique and len(v)==2010
 records={k:f.set_index('menu') for k,f in v.groupby(['proxies','rep'])}
 old=read('extensions',OLD/'results').query("series=='matched' and menu=='open'").set_index('rep')
 rng=np.random.default_rng(20261213);t0=monotonic();cert=[]
 for i in range(201):
  if i:
   pool=set(j for _,f in s.groupby(s.stratum.replace('Outside','outside'),sort=True) for j in rng.choice(f.index,f.field_group.sum(),replace=False))
  else:pool=set(np.flatnonzero(s.field_group))
  assert len(pool)==284
  closed=np.ones(566,int);closed[list(pool)]=0
  gap=(routes@closed)==0
  basic=mass(p*~gap)
  for n in (6,14):
   q=b.loc[n,i];o=old.loc[i]
   assert q.original_n==o.paired_reviews and q.original_positive==(o.required_rate>1.e-7) and q.original_conflict==o.higher_B_total_lower_floor
   proxy=w['extra'+str(n)].values
   rural=w['rural_extra'+str(n)].values
   active=ordinary&gap
   weight=(w.weight.values-proxy)*active
   local=(home[:,None]==np.arange(7))*weight[:,None]
   W=np.c_[local,(w.rural.values-rural)*active,weight]
   score=direct.T@weight
   official=np.minimum(1,good&(basic+mass(proxy*gap)>0))
   close(q.additional_priority,(proxy*active).sum());close(q.additional_meal,(proxy*gap).sum())
   assert q.additional_passage==(good&(basic==0)&(official==1)).sum()
   order=lambda g:sorted(g,key=lambda j:(-score[j],j))
   review=set().union(*(g for j,g in enumerate(near) if not official[j] and masspop[j]>0))&pool
   cap=len(review);assert cap==q.n
   ranked=set();value=mass(weight)
   for j in sorted(range(400),key=lambda j:(-value[j],j)):
    ranked.update(order((near[j]&pool)-ranked)[:cap-len(ranked)])
    if len(ranked)==cap:break
   assert len(ranked)==cap
   def certify(k,kind,group,income,goal):
    method,bound=one(routes,group,income,goal,46)
    cert.append(dict(proxies=n,rep=i,menu=k,test=kind,method=method,limit=bound))
   def gain(code,group):
    selection=set(decode(code))
    assert selection and selection<=group and len(selection)<=46
    return W[routes[:,sorted(selection)].getnnz(axis=1)>0].sum(axis=0)
   for key,m in [('A',review),('B',ranked)]:
    assert set(decode(q[key+'_review']))==m
    tot,rt=q[key+'_total'],q[key+'_rate']
    close(gain(q[key+'_max'],m)[-1],tot)
    close(100*(gain(q[key+'_min'],m)[:7]/local.sum(0)).min(),rt,3.e-7)
    certify(key,'maximum total',m,weight[:,None],np.array([tot+1.e-4]))
    certify(key,'highest minimum',m,np.c_[local,weight],np.r_[(rt+1.e-6)*local.sum(0)/100,0.])
   close(q.target,max(q.A_total,q.B_total));close(q.rate,max(q.A_rate,q.B_rate))
   assert q.conflict==(q.B_total>q.A_total+2.e-5 and q.A_rate>q.B_rate+1.e-7)
   assert q.positive==(q.rate>1.e-7)
   expected={'G':use_blocks(near,pool,cap,score),'L':use_blocks(sets['lead'],pool,cap,score),
       'D':set(order(pool)[:cap]),'N':nominations(t.meal_site_target.values,pool,cap,direct.T@local,score),'O':pool}
   out=records[n,i];assert set(out.index)==set(expected)
   for k,m in expected.items():
    a=out.loc[k];assert set(decode(a.review))==m
    for f in ['target','rate','conflict','positive','original_conflict','original_positive']:assert a[f]==q[f]
    assert a.two or not a.three
    for ok,trial in [('two','pair'),('three','triple')]:
     req=np.r_[W.sum(0)[:-1]*q.rate/100,q.target]
     if ok=='two':req[-2]=0.
     if a[ok]:
      assert (gain(a[trial],m)+3.e-5>=req).all()
      cert.append(dict(proxies=n,rep=i,menu=k,test=ok,method='feasible plan',limit=None))
     elif ok=='three' and not a.two:
      cert.append(dict(proxies=n,rep=i,menu=k,test=ok,method='pair impossible',limit=None))
     else:certify(k,ok,m,W,req)
  if i%25==0:print(i,len(cert),round(monotonic()-t0,2),flush=True)
 audit=pd.DataFrame(cert)
 assert len(audit)==5628
 save(audit,'proxy_checks')
 print(audit.method.value_counts().to_dict())
if __name__=='__main__':run()
