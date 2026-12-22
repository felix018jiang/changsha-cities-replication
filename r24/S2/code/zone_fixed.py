"""Apply the original rate to the same people grouped into expanded districts."""
from common import *
from check_portable import verify,decode,close
from rural_first import solution,ids
from independent_bound import one
from scipy.sparse import load_npz
import sys
def evidence(spec):
 assert spec in ('zone7','zoneouter')
 files=lambda k:read('Wuhan_'+k+'_siting',dtype={'list_code':str}).set_index(['rep','menu']).sort_index()
 return files('rural'),files(spec)
def run(spec):
 org,alt=evidence(spec)
 data=[]
 def step(i,menus,a,w,den,t,B,from_set,attained):
  ref=org.loc[(i,'O')]
  if not ref.positive_floor:return
  assert ref.total_required==t.total_required
  W=np.c_[w[:,:-2],w[:,-3:].sum(1)]
  goal=np.r_[den[:-2]*ref.rate_required/100,ref.total_required]
  tested={}
  for menu in ['G','D','N','O']:
   r=org.loc[(i,menu)];q=alt.loc[(i,menu)]
   for stage,j in [('same',r),('updated',q)]:
    choice=decode(j.list_code)
    if choice not in tested:
     tested[choice]=solution(a,choice,W,goal,np.zeros((a.shape[1],0)),B)
    win=tested[choice]
    data.append(dict(spec=spec,rep=i,menu=menu,invitations=stage,total=t.total_required,rate=ref.rate_required,
     original=r.guarantee,fixed=win is not None,positive=t.positive_floor,new_rate=t.rate_required,
     updated=bool(t.positive_floor and q.guarantee),selected=ids(win)))
 verify('Wuhan',spec,callback=step)
 save(pd.DataFrame(data),'Wuhan_'+spec+'_fixed')
def check(spec):
 org,alt=evidence(spec)
 x=read('Wuhan_'+spec+'_fixed',dtype={'selected':str})
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem='Wuhan_'+spec
 W=np.load(root/(stem+'.npz'))['mass']
 A=load_npz(root/(stem+'_cover.npz')).astype(int)
 Vals=np.c_[W[:,:-2],W[:,:-3].sum(1)]
 cases=org[org.positive_floor&(org.index.get_level_values(1)=='O')].index.get_level_values(0)
 assert set(x.rep)==set(cases) and len(x)==800 and not x.duplicated(['rep','menu','invitations']).any()
 proof=[]
 for i,t in x.groupby('rep'):
  ids0=decode(org.loc[(i,'O')].list_code)
  assert ids0==decode(alt.loc[(i,'O')].list_code)
  blocked=np.ones(A.shape[1],int);blocked[list(ids0)]=0
  weight=Vals*(A.dot(blocked)==0)[:,None]
  seen={}
  for y in t.itertuples():
   o=org.loc[(i,y.menu)];r=alt.loc[(i,y.menu)]
   assert y.original==o.guarantee and y.updated==bool(r.positive_floor and r.guarantee) and y.positive==r.positive_floor
   close(y.total,o.total_required);close(y.total,r.total_required)
   close(y.rate,o.rate_required,1.e-7);close(y.new_rate,r.rate_required,1.e-7)
   menu=decode(o.list_code if y.invitations=='same' else r.list_code)
   plan=decode(y.selected)
   goals=weight.sum(0)*o.rate_required/100
   goals[-1]=o.total_required
   if y.fixed:
    assert len(plan)<=44 and set(plan)<=set(menu)
    got=weight[A[:,list(plan)].getnnz(axis=1)>0].sum(0)
    assert (got+3.e-5>=goals).all()
    method,bound='plan',None
   else:
    assert not plan
    if menu not in seen:seen[menu]=one(A,menu,weight,goals,44)
    method,bound=seen[menu]
   if y.invitations=='updated' and y.positive:
    if y.new_rate>y.rate and y.updated:assert y.fixed
    if y.new_rate<y.rate and y.fixed:assert y.updated
   proof.append(dict(rep=i,menu=y.menu,stage=y.invitations,method=method,bound=bound))
 save(pd.DataFrame(proof),'Wuhan_'+spec+'_fixed_verified')
 rows=[]
 for k,z in x.groupby('menu'):
  b=z.pivot(index='rep',columns='invitations',values='fixed')
  y=z[z.invitations=='same'].set_index('rep')
  stages=pd.DataFrame(dict(original=y.original,geography=b.same,rerank=b.updated,updated=y.updated))
  assert len(stages)==100 and not stages.isna().any().any()
  r=dict(spec=spec,menu=k,n=len(y),both_positive=y.positive.sum(),rise=(y.new_rate>y.rate+3.e-7).sum(),
    fall=(y.new_rate<y.rate-3.e-7).sum(),**stages.sum().to_dict())
  for first,second in zip(stages,stages.columns[1:]):
   r[second+'_gained']=(~stages[first]&stages[second]).sum()
   r[second+'_lost']=(stages[first]&~stages[second]).sum()
  rows.append(r)
 t=pd.DataFrame(rows)
 save(t,'Wuhan_'+spec+'_fixed_summary');print(t.to_string(index=False))
if __name__=='__main__':
 for spec in sys.argv[1:] or ['zone7','zoneouter']:
  if spec=='--check':continue
  if '--check' not in sys.argv:run(spec)
  check(spec)
