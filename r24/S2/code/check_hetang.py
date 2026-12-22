"""Replay both Zhuzhou tests. Check each witness and bound independently."""
from common import *
from check_portable import decode,close
from check_calibrate import use_blocks
from independent_bound import one
from scipy.sparse import load_npz
from time import monotonic
def run():
 start=monotonic();proof=[]
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem='Zhuzhou_rural'
 info=np.load(root/(stem+'.npz'),allow_pickle=False)
 s=np.load(root/(stem+'_strata.npz'))['mass']
 homes=info['district'];cols=info['groups_G'];ptr=info['offset_G']
 orig=read(stem+'_siting',dtype={'list_code':str}).set_index(['rep','menu'])
 assert len(orig)==800
 ref=read('Zhuzhou_eight_targets',dtype={'total_plan':str,'minimum_plan':str}).set_index('rep')
 assert ref.index.tolist()==list(range(1,201))
 for exercise,n in [('waivers',9),('eight',8)]:
  full=n==9
  rng=np.random.default_rng(20261217+430200)
  selected=np.flatnonzero((homes>=9-n))
  index=dict(zip(selected,range(len(selected))))
  groups=[[index[j] for j in cols[a:b] if j in index] for a,b in zip(ptr,ptr[1:])]
  pop=s[:,9-n:]
  W=np.column_stack([pop.sum(axis=2),pop[:,:,0].sum(axis=1),pop.sum(axis=(1,2))])
  A=load_npz(root/(stem+'_cover.npz'))[:,selected].astype(int)
  J=load_npz(root/(stem+'_air.npz'))[:,selected].astype(float)
  buckets=[np.flatnonzero(homes[selected]==j) for j in range(9-n,9)]
  odds=[j for j,g in enumerate(buckets) if len(g)%2==1]
  cases=read('Zhuzhou_'+exercise,dtype={'review':str,'selected':str})
  assert not cases.duplicated(['rep','menu','omit','rural']).any()
  entries={k:r for k,r in cases.groupby('rep')}
  for i in range(1,201):
   plus=set(rng.permutation(odds)[:(len(odds)+1)//2])
   pool=set(k for j,g in enumerate(buckets) for k in rng.choice(g,len(g)//2+int(j in plus),replace=False))
   assert len(pool)==(48 if full else 47)
   h=np.ones(len(selected),int);h[list(pool)]=0
   gain=W*((A@h)==0)[:,None]
   den=gain.sum(0)
   def union(code,allowed):
    js=set(decode(code))
    assert js and js<=allowed and len(js)<=8
    return gain[A[:,sorted(js)].getnnz(axis=1)>0].sum(0)
   def test(k,j,goal,kind,allow,weight,demand,code=''):
    if code:
     assert np.all(union(code,allow)+3.e-5>=demand)
     method,bound='feasible plan',None
    else:method,bound=one(A,allow,weight,demand,8)
    proof.append(dict(study=exercise,rep=i,menu=k,omit=j,rural=goal,kind=kind,method=method,limit=bound))
   if full:
    u=orig.loc[i,'O']
    T,r=u.total_required,u.rate_required
   else:
    z=ref.loc[i]
    close(z.gap,den[-1]);close(z.older,W[:,-1].sum())
    assert pool==set(decode(z.candidates))
    close(z.total,union(z.total_plan,pool)[-1])
    close(z.rate,(100*union(z.minimum_plan,pool)[:n]/den[:n]).min(),3.e-7)
    test('O',0,False,'highest total',pool,gain[:,[-1]],np.array([z.total+1.e-4]))
    test('O',0,False,'highest minimum',pool,gain,np.r_[(z.rate+1.e-6)*den[:n]/100,0.,0.])
    T,r=.90*z.total,.50*z.rate
   if r<=1.e-7:
    assert i not in entries
    continue
   v=J.T@gain
   individual=sorted(pool,key=lambda j:(-v[j,-1],j))
   local=set()
   for j in range(n):
    b=sorted(pool,key=lambda k:(-v[k,j],k))
    local.update(k for k in b[:26//n+int(j<26%n)] if v[k,j]>0)
   local.update([k for k in individual if k not in local][:26-len(local)])
   expected=dict(O=pool,D=set(individual[:26]),G=use_blocks(groups,pool,26,v[:,-1]),N=local)
   if full:
    for name,b in expected.items():assert b==set(decode(orig.loc[i,name].list_code))
   x=entries[i]
   assert set(x.omit)==(set(range(1,10)) if full else {0}) and len(x)==(72 if full else 8)
   for p in x.itertuples():
    allowed=expected[p.menu]
    assert set(decode(p.review))==allowed
    req=np.r_[den[:-1]*r/100,T]
    if p.omit:req[p.omit-1]=0.
    if not p.rural:req[-2]=0.
    assert bool(decode(p.selected))==p.possible
    test(p.menu,p.omit,p.rural,'joint',allowed,gain,req,p.selected if p.possible else '')
   if i%25==0:print(exercise,i,len(proof),round(monotonic()-start,2),flush=True)
 out=pd.DataFrame(proof)
 assert len(out)==400+193*72+8*(ref.rate>2.e-7).sum()
 save(out,'Zhuzhou_hetang_checks')
 print(len(out),out.method.value_counts().to_dict())
if __name__=='__main__':run()
