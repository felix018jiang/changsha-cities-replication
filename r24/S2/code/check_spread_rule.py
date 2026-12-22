"""Independent reconstruction, opening feasibility and proof that fewer swaps would fail."""
from common import *
from scipy.sparse import csr_matrix,vstack
from check_settlement import check,ids
from check_portable import close
from independent_bound import one
from time import monotonic

def run():
 edits=read('spread_edits',dtype={'selection':str,'new':str,'dropped':str})
 policies=read('spread_rules',dtype={'admitted':str,'pair':str,'triple':str,'spread':str})
 maxima=read('spread_optima').query('k>0')
 assert len(edits)==627 and len(policies)==182*7 and not policies.duplicated(['rep','score','slots']).any()
 assert not edits.duplicated(['rep','minimum']).any()
 assert set(zip(maxima.rep,maxima.k))==set(zip(edits.rep,edits.minimum))
 old=read('nomination_choices').query('layer=="rural" and positive').set_index(['rep','k'])
 assert set(old.index.get_level_values(0))==set(policies.rep)
 ch=read('registry_720',OLD/'data',dtype={'air':str},keep_default_na=False)
 rows=[];cols=[]
 for i,tx in enumerate(ch.air):
  t=ids(tx);rows.extend([i]*len(t));cols.extend(t)
 direct=csr_matrix((np.ones(len(cols)),(rows,cols)),shape=(len(ch),566))
 dist=read('targets',OLD/'data').meal_site_target.to_list()
 checks=[];issues=[]
 begin=monotonic()
 def visit(rep,pool,lists,A,ind,home,p,den,rural,quota,T,floor,actual):
  if floor<=1.e-7:return
  orig=lists['nominated']
  V=rural*ind;M=np.column_stack([V*(home==i) for i in range(7)])
  M=M[:,M.sum(0)>0]
  flags=(A.T@M)>0
  require=np.r_[den*floor/100,V.sum()*floor/100,T]
  W=np.c_[np.eye(7)[home]*(p*ind)[:,None],V,p*ind]
  n,d=W.shape;N=len(orig)
  # An auxiliary demand for each district records presence of any rural gain.
  # One auxiliary origin per original nominee counts its selection.
  B=vstack([A,csr_matrix(flags.T.astype(float)),csr_matrix((np.ones(N),(np.arange(N),sorted(orig))),shape=(N,A.shape[1]))],format='csr')
  weights=np.zeros((len(p)+6+N,d+3))
  weights[:n,:d]=W;weights[n:n+6,d]=1.;weights[n+6:,d+1]=1.;weights[:,-1]=weights.sum(1)
  last=-1
  for item in edits[edits.rep==rep].sort_values('minimum').itertuples():
   k=item.minimum;c=item.edits;chosen=set(ids(item.selection))
   incoming=set(ids(item.new));out=set(ids(item.dropped))
   assert item.reviews==quota==N and len(out)==len(incoming)==c>=last
   assert incoming==chosen-orig and out<=orig and not out&chosen
   assert chosen<=lists['open']
   approved=(orig-out)|incoming
   assert chosen<=approved and len(approved)==N
   gain,val,rate=actual(item.selection,approved)
   assert val>=T-2.e-5 and V[gain].sum()>=require[-2]-2.e-5
   close(val,item.total);close(V[gain].sum(),item.rural)
   assert (M[gain].sum(0)>0).sum()==item.districts>=k
   if c==0:bound='nonnegative'
   elif last==c:bound='earlier lower bound'
   else:bound=one(B,pool,weights,np.r_[require,k,46-(c-1),0],46)[0]
   last=c;checks.append(dict(rep=rep,minimum=k,lower=bound,edits=c))
  raw=[quota*v for v in dist];s=sum(dist)
  size=[r//s for r in raw]
  order=sorted(range(7),key=lambda j:(-(raw[j]%s),j))
  for j in order[:quota-sum(size)]:size[j]+=1
  direct_total=direct.T@(p*ind)
  priorities=[direct.T@(p*ind*(home==j)) for j in range(7)]
  def rank(score):return sorted(pool,key=lambda t:(-score[t],t))
  for z in policies[policies.rep==rep].itertuples():
   use=set()
   for h,num in enumerate(size):
    mat=A if z.score=='Walk' else direct
    keys=mat.T@(V*(home==h))
    lead=[w for w in rank(keys)[:min(num,z.slots)] if keys[w]>0]
    rem=[v for v in rank(priorities[h]) if v not in lead and priorities[h][v]>0]
    use.update((lead+rem)[:num])
   use.update([v for v in rank(direct_total) if v not in use][:quota-len(use)])
   assert set(ids(z.admitted))==use and len(use-orig)==z.edits
   assert z.potential==flags[list(use)].any(0).sum()
   if z.score=='Direct':
    item0=old.loc[rep,z.slots]
    assert use==set(ids(item0.admitted)) and z.two==item0.joint and z.three==item0.settlement_joint
   assert z.two>=z.three>=z.all_six
   statuses=[]
   for g,ok,sites in [(-1,z.two,z.pair),(1,z.three,z.triple),(6,z.all_six,z.spread)]:
    req=require.copy()
    if g<0:req[-2]=0
    if ok:
     gain,val,rate=actual(sites,use)
     assert val>=T-2.e-5 and V[gain].sum()>=req[-2]-2.e-5 and (M[gain].sum(0)>0).sum()>=g
     reason='selection'
    elif statuses and statuses[-1]!='selection':reason='earlier failure'
    else:
     assert not ids(sites)
     reason=one(B,use,weights,np.r_[req,max(0,g),0,0],46)[0]
    statuses.append(reason)
   issues.append(dict(rep=rep,score=z.score,slots=z.slots,two=statuses[0],three=statuses[1],all_six=statuses[2]))
  if rep%20==0:print(rep,len(checks),len(issues),round(monotonic()-begin,2),flush=True)
 check(visit)
 assert len(checks)==len(edits) and len(issues)==len(policies)
 save(pd.DataFrame(checks),'spread_edit_checks');save(pd.DataFrame(issues),'spread_rule_checks')
 rows=[]
 base=policies.query('slots==0').set_index('rep')
 for (name,k),x in policies.groupby(['score','slots']):
  y=x.set_index('rep')
  assert y.index.equals(base.index)
  stats=dict(score=name,k=k,edits=y.edits.median(),potential=y.potential.eq(6).sum())
  for feature in ['two','three','all_six']:
   stats[feature]=y[feature].sum()
   stats[feature+'_lost']=(base[feature]&~y[feature]).sum()
   stats[feature+'_gained']=(~base[feature]&y[feature]).sum()
  rows.append(stats)
 s=pd.DataFrame(rows)
 save(s,'spread_rule_summary')
 a=edits.groupby('minimum',as_index=False).agg(cases=('rep','size'),unchanged=('edits',lambda v:v.eq(0).sum()),single=('edits',lambda v:v.eq(1).sum()),low=('edits','min'),median=('edits','median'),high=('edits','max'))
 named=read('spread_summary').query('requirement>0')
 assert np.array_equal(a.unchanged,named.nominated)
 save(a,'spread_edit_summary')
 print(s.to_string(index=False));print(a.to_string(index=False));print('All checks passed')
if __name__=='__main__':run()
