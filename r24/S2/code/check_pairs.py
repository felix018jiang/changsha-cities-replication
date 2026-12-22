"""Independent audit using every residential row and all pairs of unavailable addresses."""
from common import *
from independent_bound import one
from check_stability import matrix
from check_settlement import ids
from collections import Counter
from itertools import combinations
from time import monotonic

def check():
 start=monotonic()
 facts=read('paired_losses',dtype={'pair':str})
 plans=read('paired_plans',dtype={'sites':str})
 loc=read('matched_stability',dtype={'list_code':str}).query('positive')
 rev=read('nominated_minimum_cost',dtype={'reviewed':str}).set_index(['rep','promise'])
 past=loc.set_index(['rep','promise','menu'])
 required=set(past.index)|{(r.rep,r.promise,'revised') for r in loc.itertuples() if r.menu=='open' and r.robust}
 assert required==set(zip(facts.rep,facts.promise,facts.menu)) and len(required)==len(facts)
 assert len(loc)==182*4*2 and not past.index.duplicated().any()
 s=read('registry_720',OLD/'data',keep_default_na=False,dtype={'foot':str})
 zones=read('areas',OLD/'data').set_index('circle')
 districts=read('targets',OLD/'data').district.tolist()
 home=zones.loc[s.circle,'district'].map(districts.index).values
 extra=read('smod_weights',D)
 np.testing.assert_allclose(extra.weight,s.weight,rtol=0,atol=2.e-6)
 a=matrix(s.foot,566);z=s[['care','day','park','meal']].sum(axis=1).to_numpy()==0
 plan_map={k:[set(ids(x)) for x in q.sites] for k,q in plans.groupby(['rep','promise','menu'])}
 assert all(len(ids(x))>0 for x in plans.sites)
 hist=Counter()
 out=[]
 for i,g in facts.groupby('rep'):
  opened=past.loc[(i,'two','open')]
  pool=set(ids(opened.list_code))
  ad=np.ones(566,int);ad[list(pool)]=0
  available=(a@ad==0)&z
  demand=s.weight.to_numpy()*available
  district=np.column_stack([demand*(home==q) for q in range(len(districts))])
  for row in g.itertuples():
   h=row.promise;m=row.menu
   old=past.loc[(i,h,m if m!='revised' else 'nominated')]
   allowed=set(ids(old.list_code))
   if m=='revised':
    assert past.loc[(i,h,'open')].robust and row.initial and row.one
    if not old.robust:allowed=set(ids(rev.loc[(i,h)].reviewed))
   else:assert row.initial==old.initial and row.one==old.robust
   assert len(allowed)==row.n_names and allowed<=pool
   assert row.review_budget==past.loc[(i,h,'nominated')].n_review
   assert row.n_names==(284 if m=='open' else row.review_budget)
   G=district if h=='two' else np.column_stack([district,extra.rural.values*available])
   weights=np.column_stack([G,demand])
   targets=np.r_[G.sum(0)*old.rate/100,old.total]
   report=dict(rep=i,promise=h,menu=m)
   choices=plan_map.pop((i,h,m),[])
   assert len(choices)==row.plans and row.both==bool(choices)
   missing=set(ids(row.pair))
   assert len(missing)==(2 if row.one and not row.both else 0)
   assert row.initial>=row.one>=row.both and row.state in ('fails at one','initial failure','certified','reach','joint')
   if not row.one:
    hist['already failed']+=1
    continue
   if row.both:
    assert row.state=='certified'
    # A bit represents an independently checked feasible portfolio. For any
    # pair their union of bits must omit at least one such portfolio.
    flag={v:0 for v in allowed}
    for j,selection in enumerate(choices):
     assert 1<=len(selection)<=46 and selection<=allowed
     served=a[:,sorted(selection)].getnnz(axis=1)>0
     totals=weights[served].sum(0)
     assert np.all(totals+3.e-5>=targets),(report,totals-targets)
     for u in selection:flag[u]|=1<<j
    mask=(1<<len(choices))-1
    assert all((flag[u]|flag[v])!=mask for u,v in combinations(allowed,2))
    used=sum(bool(y) for y in flag.values())
    assert used==row.union and row.within==(used<=row.review_budget)
    count=len(allowed)*(len(allowed)-1)//2
    hist['pairs checked']+=count
    out.append(dict(**report,proof='enumerated pairs',pairs=count))
   else:
    assert row.state in ('reach','joint') and missing<=allowed and not row.within
    why,upper=one(a,allowed-missing,weights,targets,46)
    hist[why]+=1
    out.append(dict(**report,proof=why,upper=upper,pairs=1))
 assert not plan_map
 t=facts.groupby(['promise','menu']).agg(partitions=('rep','size'),initial=('initial','sum'),one=('one','sum'),both=('both','sum'),compact=('within','sum'),max_union=('union','max'),queries=('attempts','sum')).reset_index()
 pd.testing.assert_frame_equal(t,read('paired_summary'),check_dtype=False)
 for h,f in facts.groupby('promise'):
  top=f[f.menu=='open'].set_index('rep').both
  assert all((not r.both) or top.loc[r.rep] for r in f.itertuples())
  if h=='rural':
   two=facts[facts.promise=='two'].set_index(['rep','menu'])
   for r in f[f.menu!='revised'].itertuples():assert not r.both or two.loc[(r.rep,r.menu)].both
 assert len(out)==facts.one.sum()
 save(pd.DataFrame(out),'paired_verified')
 print(len(out),dict(hist),round(monotonic()-start,2))
if __name__=='__main__':check()
