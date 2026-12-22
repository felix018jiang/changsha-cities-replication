"""Verify all population screens. Independent weight construction and lower bounds.
A witness establishes the upper bound on exceptions, and a separate relaxation or
integer test rejects one fewer. Only positive, originally attainable targets enter.
"""
from common import *
from check_portable import verify,decode,close
from check_stability import matrix
from scipy.sparse import load_npz,hstack,vstack,csr_matrix,eye
from scipy.optimize import linprog
from collections import Counter
from time import monotonic
import sys,warnings

def certify(inc,W,req,K,bad,minimum):
 if minimum==0:return 'nonnegative',0.
 budget=minimum-1
 # Give all locations passing the test for free, then credit each
 # exception's independent reach, ignoring duplication and the opening limit.
 base=inc[:,~bad].getnnz(axis=1)>0
 residual=inc[~base][:,bad].T@W[~base]
 cutoff=req-1.e-7
 keep=cutoff>1.e-9
 live=cutoff[keep]
 def ratio(v):return float((v[keep]/live).min())
 upper=W[base].sum(0)
 if budget:upper+=np.sort(residual,axis=0)[-budget:].sum(0)
 basic=ratio(upper)
 if basic<1.-1.e-8:return 'free qualifying sites',basic
 # Overcount overlapping beneficiaries at the best K openings in each group.
 benefit=inc.T@W
 first=benefit[~bad]
 top=np.sort(first,axis=0)[-K:].sum(0)
 both=np.vstack([np.sort(first,axis=0)[-K:],np.sort(benefit[bad],axis=0)[-budget:]]) if budget else first
 value=ratio(np.sort(both,axis=0)[-K:].sum(0) if budget else top)
 if value<1.-1.e-8:return 'opening seats',value
 # Independent, normalised maximisation of the jointly attainable factor.
 # Nonnegative multipliers furnish an upper bound even with a residual.
 use=inc.getnnz(axis=0)>0
 a=inc[:,use].astype(float)
 ok=(a.getnnz(axis=1)>0)&(W[:,keep].sum(1)>0)
 a=a[ok];cost=bad[use]
 wt=W[ok][:,keep]
 m,n=a.shape;q=len(live)
 C=vstack([hstack([csr_matrix(np.vstack([np.ones(n),cost])),csr_matrix((2,m))]),
   hstack([-a,eye(m)]),hstack([csr_matrix((q,n)),-csr_matrix((wt/live).T)])],format='csr')
 L=hstack([C,csr_matrix(np.r_[np.zeros(2+m),np.ones(q)][:,None])],format='csr')
 rhs=np.r_[K,budget,np.zeros(m+q)]
 goal=np.r_[np.zeros(n+m),1.]
 bounds=np.r_[np.ones(n+m),2.]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  task=linprog(-goal,A_ub=L,b_ub=rhs,bounds=np.column_stack([np.zeros(len(bounds)),bounds]),method='highs')
 dual=np.nan
 if task.success:
  y=np.maximum(-task.ineqlin.marginals,0.)
  dual=float(rhs@y+np.maximum(goal-y@L,0.)@bounds+1.e-10)
  if dual<1-1.e-8:return 'LP dual',dual
 # Independent feasibility with one Boolean per location and per distinct
 # opportunity set. Round benefits up and requirements down, so failure suffices.
 
 from ortools.sat.python import cp_model
 from collections import defaultdict
 terms=defaultdict(lambda:np.zeros(q,dtype=np.int64))
 a.sort_indices();scale=10**7
 for j in range(m):
  row=tuple(a.indices[a.indptr[j]:a.indptr[j+1]])
  terms[row]+=np.ceil(wt[j]*scale).astype(np.int64)+(wt[j]>0)
 cp=cp_model.CpModel()
 x=[cp.new_bool_var('') for _ in range(n)]
 cp.add(sum(x)<=int(K));cp.add(sum(x[j] for j in np.flatnonzero(cost))<=int(budget))
 sums=[[] for _ in range(q)]
 for row,mass in terms.items():
  if len(row)==1:b=x[row[0]]
  else:
   b=cp.new_bool_var('')
   cp.add_bool_or([x[j] for j in row]).only_enforce_if(b)
  for j in np.flatnonzero(mass):sums[j].append(int(mass[j])*b)
 for k,target in enumerate(live):cp.add(sum(sums[k])>=int(np.floor(target*scale)))
 runner=cp_model.CpSolver()
 runner.parameters.max_time_in_seconds=2. if n<350 else .35
 runner.parameters.num_workers=2
 runner.parameters.random_seed=20261217
 status=runner.solve(cp)
 if status==cp_model.INFEASIBLE:return 'integer upper bound',dual
 # A second, separate decision formulation pools origins which have
 # exactly the same available providers, with upward-rounded benefits.
 # It asks about the feasibility of one fewer opening below the guideline.
 from scipy.optimize import Bounds,milp,LinearConstraint
 pics=[(k,v) for k,v in terms.items() if len(k)>1]
 uc=len(pics)
 seen=np.zeros((q,n+uc))
 for group,credit in terms.items():
  if len(group)==1:seen[:,group[0]]+=credit/scale
 rights=np.zeros((uc,n+uc))
 for j,(group,credit) in enumerate(pics):
  rights[j,n+j]=1
  rights[j,list(group)]=-1
  seen[:,n+j]=credit/scale
 aims=np.floor(live*scale)/scale
 caps=np.vstack([np.ones(n),cost])
 ctrl=vstack([hstack([csr_matrix(caps),csr_matrix((2,uc))]),csr_matrix(rights),-csr_matrix(seen)],format='csr')
 ends=np.r_[K,budget,np.zeros(uc),-aims]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  chk=milp(np.zeros(ctrl.shape[1]),integrality=np.ones(ctrl.shape[1]),bounds=Bounds(0.,1.),
       constraints=LinearConstraint(ctrl,-np.inf,ends),options=dict(primal_feasibility_tolerance=1.e-9,
       mip_feasibility_tolerance=1.e-9,mip_rel_gap=0.,time_limit=55.))
 if chk.status==2:return 'pooled integer',dual
 raise RuntimeError((runner.status_name(status),budget,n,dual,live.tolist(),chk.message))

def screens(city):
 q=read(city+'_market_population').set_index('location')
 assert q.index.to_list()==list(range(len(q))) and q.direct.ge(q.walk-1.e-6).all()
 if city=='Circles':return q
 p=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 root=p/(city+'_rural')
 A=load_npz(str(root)+'_cover.npz').tocsc()
 B=load_npz(str(root)+'_air.npz').tocsc()
 with np.load(str(root)+'.npz') as d:w=d['mass'][:,-3:]
 allage=w.sum(axis=1)
 for k,J in [('direct',B),('walk',A)]:
  unrolled=np.array([allage[J.indices[J.indptr[i]:J.indptr[i+1]]].sum() for i in range(J.shape[1])])
  np.testing.assert_allclose(q[k].values,unrolled,rtol=0,atol=2.e-5)
 inv=read(city+'_market_inventory').set_index(['metric','threshold','group'])
 geo=read(city+'_market_original').set_index(['metric','threshold','group'])
 assert inv.index.is_unique and geo.index.is_unique and len(inv)==len(geo)==24
 before=A.getnnz(axis=1)>0
 for method in ('direct','walk'):
  for cut in (600,800,1000):
   loc=np.flatnonzero(q[method].to_numpy()>=cut)
   keep=A[:,loc].getnnz(axis=1)>0
   for key,b in [('Rural',w[:,0]),('Other',w[:,1]),('Centre',w[:,2]),('All',allage)]:
    r=inv.loc[method,cut,key]
    v=geo.loc[method,cut,key]
    num=b[before].sum();new=b[keep].sum()
    assert r.city==city and r.eligible==len(loc) and r.sites==len(q)
    close(r.before,num);close(v.before,num);close(r.after,new);close(v.after,new)
    close(r.population,b.sum());close(r.loss,num-new);close(r.retained,100*new/num if num>0 else np.nan)
    close(r.before_pct,100*num/b.sum());close(r.after_pct,100*new/b.sum())
    both=A[b>0].getnnz(axis=0)>0
    assert v.reachable==both.sum() and v.retained==both[loc].sum()
    close(v.largest,q[method].to_numpy()[both].max() if both.any() else np.nan)
 return q

def run(city):
 started=monotonic()
 old=city=='Circles'
 q=screens(city)
 file=city+'_market_cases'
 raw=read(file,dtype={'selected':str})
 rows=raw.set_index(['rep','standard','metric','threshold'])
 assert rows.index.is_unique and len(rows)==2400 and (rows.city==city).all()
 out=[];hist=Counter()
 attr=read(city+'_market_parts',dtype={'total_selection':str,'district_selection':str}).set_index(['rep','metric'])
 assert attr.index.is_unique
 checked=set();proof=[]
 def check_limit(i,rate,target,mode,joint,inc,G,pool,den,bad,K):
  key=i,mode
  x=attr.loc[key]
  assert x.city==city and x.K==K
  close(rate,x.needed_rate);close(target,x.needed_total)
  ceiling=G[inc[:,~bad].getnnz(axis=1)>0].sum(0)
  close(x.screened_total,ceiling.sum());close(x.screened_rate,100*(ceiling/den).min())
  def part(label,selection,expected,component,ask):
   ids=decode(selection)
   assert set(ids)<=set(pool) and 0<len(ids)<=K
   selected=np.isin(pool,list(ids))
   hit=inc[:,selected].getnnz(axis=1)>0
   assert (component[hit].sum(0)>=ask-4e-5).all()
   count=int(bad[selected].sum())
   assert count==expected
   reason,bound=certify(inc,component,ask,K,bad,count)
   proof.append(dict(city=city,rep=i,metric=mode,component=label,exceptions=count,method=reason,upper=bound))
   return count
  amount=part('total',x.total_selection,x.total,G.sum(1,keepdims=True),np.array([target]))
  floor=part('district',x.district_selection,x.minimum,G,den*rate/100)
  assert joint==x.joint and joint>=max(amount,floor)
  assert x.further==joint-max(amount,floor) and x.vs_total==joint-amount
  assert (x.zero_total,x.zero_minimum,x.zero_both)==(amount==0,floor==0,joint==0)
  assert x.tradeoff==(amount==floor==0 and joint>0)
  group='rural' if old else 'rural_half'
  rural=rows.loc[(i,group,mode,800)]
  if rural.initial:
   assert x.with_rural==rural.exceptions and x.additional_rural==x.with_rural-x.joint>=0
  else:assert pd.isna(x.with_rural) and pd.isna(x.additional_rural)
  checked.add(key)
 def test(i,std,pool,A,groups,totals,den,w_rural,min_d,min_r,K,target,rate,initial,positive):
  benefit=np.column_stack([groups,totals])
  req=np.r_[den*rate/100,target]
  valid=positive and initial
  pool=np.array(sorted(pool),int)
  inc=A[:,pool]
  memo={}
  for mode in ('walk','direct'):
   prev=-1
   for cut in [600,800,1000]:
    z=rows.loc[(i,std,mode,cut)]
    assert z.positive==positive and z.initial==valid and int(z.K)==K
    close(z.rate,rate);close(z.target,target)
    mark=q[mode].to_numpy()[pool]<cut
    assert z.offers==len(pool) and z.eligible==(~mark).sum()
    if not valid:
     assert pd.isna(z.selected) and pd.isna(z.exceptions) and pd.isna(z.actual)
     continue
    sites=decode(z.selected)
    assert set(sites)<=set(pool) and 0<len(sites)<=K
    used=A[:,sites].getnnz(axis=1)>0
    amount=benefit[used].sum(0)
    assert (amount>=req-4.e-5).all()
    charge=int((q[mode].to_numpy()[list(sites)]<cut).sum())
    assert z.exceptions==charge>=prev
    prev=charge
    if mode=='direct':assert memo[cut]>=charge
    memo[cut]=charge
    close(z.actual,amount[-1])
    close(z.district,100*(amount[:len(min_d)]/min_d).min())
    close(z.rural,100*w_rural[used].sum()/min_r)
    why,bound=certify(inc,benefit,req,K,mark,charge)
    if std in ('two','district_half') and cut==800:
     check_limit(i,rate,target,mode,charge,inc,groups,pool,den,mark,K)
    hist[why]+=1
    out.append(dict(city=city,rep=i,standard=std,metric=mode,threshold=cut,exceptions=charge,proof=why,upper=bound))
 if not old:
  baseline=read(city+'_transfer_losses').query('menu=="O"').set_index(['rep','standard'])
  def check(i,choices,A,w,den,target,B,from_set,attained):
   for std,end in [('district_half',-3),('rural_half',-2)]:
    z=baseline.loc[i,std]
    test(i,std,choices['O'],A,w[:,:end],w[:,:-3].sum(1),den[:end],w[:,-3],den[:-3],den[-3],B,
     target.total_at_open_max*.9,target.rate_at_open_maximin*.5,bool(z.initial),bool(z.positive))
   if i%50==0:print(city,i,dict(hist),round(monotonic()-started,1),flush=True)
  verify(city,'rural',callback=check)
 else:
  s=read('registry_720',OLD/'data',keep_default_na=False,dtype={'foot':str})
  sectors=read('areas',OLD/'data').set_index('circle').loc[s.circle,'district']
  districts=read('targets',OLD/'data').district.tolist()
  label=sectors.map(districts.index).to_numpy()
  in_rural=read('smod_weights',D)
  np.testing.assert_allclose(in_rural.weight,s.weight,rtol=0,atol=2.e-6)
  A=matrix(s.foot,566)
  eligible=s[['care','day','park','meal']].sum(axis=1).to_numpy()==0
  matched=read('matched_stability',dtype={'list_code':str}).query('menu=="open"').set_index(['rep','promise'])
  for i in range(1,201):
   pool=decode(matched.loc[(i,'two'),'list_code'])
   excluded=np.ones(566,int);excluded[list(pool)]=0
   new=(A@excluded==0)&eligible
   total=s.weight.to_numpy()*new
   rural=in_rural.rural.to_numpy()*new
   region=np.column_stack([total*(label==j) for j in range(7)])
   for standard,group in [('two',region),('rural',np.column_stack([region,rural]))]:
    base=matched.loc[i,standard]
    assert pool==decode(base.list_code)
    test(i,standard,pool,A,group,total,group.sum(0),rural,region.sum(0),rural.sum(),46,
       base.total,base.rate,bool(base.initial),bool(base.positive))
   if i%50==0:print(city,i,dict(hist),round(monotonic()-started,1),flush=True)
 assert set(attr.index)==checked and len(proof)==2*len(checked)
 save(pd.DataFrame(proof,columns=['city','rep','metric','component','exceptions','method','upper']),city+'_market_part_checks')
 s=read(city+'_market_attribution')
 assert len(s)==2 and set(s.metric)=={'walk','direct'}
 for r in s.itertuples():
  a=attr.reset_index()
  a=a[a.metric==r.metric];f=a.dropna(subset=['additional_rural'])
  assert r.n==len(a) and r.rural_cases==len(f)
  def med(x):return float(np.median(x.to_numpy())) if len(x) else np.nan
  for field,value in {
    'total_only':(a.total==0).sum(),'district_only':(a.minimum==0).sum(),'joint':(a.joint==0).sum(),
    'total_without_joint':((a.total==0)&(a.joint>0)).sum(),'tradeoff':a.tradeoff.sum(),
    'total_ceiling':(a.screened_total+3.e-5<a.needed_total).sum(),'district_ceiling':(a.screened_rate+2.e-7<a.needed_rate).sum(),
    'increase':(a.joint>a.total).sum(),'extra':((a.joint>a.total)&(a.joint>a.minimum)).sum(),
    'median_total':med(a.total),'median_floor':med(a.minimum),'median_joint':med(a.joint),'median_delta':med(a.joint-a.total),
    'before':(f.joint==0).sum(),'after':(f.with_rural==0).sum(),'changed':(f.with_rural>f.joint).sum(),
    'median_two':med(f.joint),'median_three':med(f.with_rural),'median_increase':med(f.with_rural-f.joint)}.items():
   close(getattr(r,field),value)
 counts=read(city+'_market_totals')
 assert len(out)==raw.initial.sum() and len(counts)==12 and not counts.duplicated(['metric','standard','threshold']).any()
 for r in counts.itertuples():
  x=raw[(raw.metric==r.metric)&(raw.threshold==r.threshold)&(raw.standard==r.standard)]
  assert len(x)==200 and r.positive==x.positive.sum() and r.initial==x.initial.sum()
  exceptions=x.exceptions.dropna()
  assert len(exceptions)==r.initial
  pos=exceptions[exceptions>0]
  assert r.strict==(exceptions==0).sum() and r.needs_exception==len(pos) and r.one==(exceptions==1).sum()
  assert r.more==(exceptions>1).sum() and r.slots==x.K.unique().item()
  close(r.eligible_median,x.eligible.median());close(r.minimum,pos.min());close(r.maximum,pos.max())
  close(r.median,pos.median() if len(pos) else np.nan)
 save(pd.DataFrame(out,columns=['city','rep','standard','metric','threshold','exceptions','proof','upper']),city+'_market_checks')
 print(city,'Population screen verified',len(out),dict(hist),flush=True)
if __name__=='__main__':
 for city in sys.argv[1:] or ['Circles',*META]:run(city)
