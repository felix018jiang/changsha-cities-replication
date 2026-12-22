"""A missing district in the register. Remove one requirement or redraw without the district."""
from common import *
from check_portable import verify
from district_profiles import layer
from rural_first import solution
from optimizer import ids,Problem
from profiles import ctx
from scipy.sparse import load_npz
from types import SimpleNamespace
from time import monotonic
keys=('O','G','D','N')
def play(A,m,w,den,T,r,B):
 goals=np.r_[r*den[:-2]/100.,T]
 W=np.c_[w[:,:-2],w[:,-3:].sum(1)]
 for j,c in m.items():
  for district in range(9) if w.shape[1]==12 else (-1,):
   req=goals.copy()
   if district>=0:req[district]=0.
   prior=None
   for third in [True,False]:
    if not third:req[-2]=0.
    site=solution(A,c,W,req,np.zeros((A.shape[1],0),bool),B) if third or prior is None else prior
    prior=site
    yield dict(menu=j,omit=district+1,rural=third,possible=site is not None,
       selected=ids(site) if site is not None else '',review=ids(c))
def run():
 t=monotonic()
 rows=[];goals=[];plans=[]
 def waive(i,menus,A,w,den,target,B,from_set,attained):
  assert B==8
  if target.rate_required<1.e-7:return
  for row in play(A,{k:menus[k] for k in keys},w,den,target.total_required,target.rate_required,B):
   rows.append(dict(rep=i,**row))
  if i%25==0:print('district exemption',i,round(monotonic()-t,1),flush=True)
 verify('Zhuzhou','rural',callback=waive)
 x=pd.DataFrame(rows);assert len(x)==193*9*8
 save(x,'Zhuzhou_waivers')
 print(x.groupby(['omit','menu']).possible.sum().unstack().to_string())
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem='Zhuzhou_rural'
 info=np.load(root/(stem+'.npz'),allow_pickle=False)
 assert info['labels'].tolist()==[f'D{j:02d}' for j in range(1,10)]
 homes=info['district'];sites=np.flatnonzero(homes!=0)
 assert len(sites)==94 and len(homes)==95
 unit,A=layer('Zhuzhou','rural')
 J=load_npz(root/(stem+'_air.npz'))
 p=unit[:,1:]
 q=np.c_[p.sum(2),p.sum(1)]
 ids0=info['groups_G'];ptr=info['offset_G']
 pos=np.full(len(homes),-1,int);pos[sites]=np.arange(len(sites))
 members=pos[ids0]
 d=SimpleNamespace(district=homes[sites]-1,cover=A[:,sites].astype(bool),air=J[:,sites].astype(bool),mass=q,
    groups_G=members[members>=0],offset_G=np.r_[0,np.cumsum(members>=0)][ptr])
 assert d.mass.shape[1]==11
 for i,c in ctx('Zhuzhou',d):
  assert len(c.candidates)==47 and (c.K,c.B)==(26,8)
  model=Problem(c,'O')
  v=model.solve();r=model.solve('rate')
  goals.append(dict(rep=i,older=q[:,-3:].sum(),gap=c.den[-3:].sum(),total=v.total,rate=r.rate,
    total_plan=v.sites,minimum_plan=r.sites,candidates=ids(c.candidates)))
  if r.rate>1.e-7:
   for h in play(c.mat,{k:c.menus[k] for k in keys},c.mass,c.den,.9*v.total,.5*r.rate,c.B):
    for label in ['review','selected']:
     h[label]=ids(c.candidates[[int(t) for t in h[label].split()]]) if h[label] else ''
    plans.append(dict(rep=i,**h))
  if i%25==0:print('new study area',i,round(monotonic()-t,2),flush=True)
 targets=pd.DataFrame(goals)
 save(targets,'Zhuzhou_eight_targets')
 out=pd.DataFrame(plans)
 save(out,'Zhuzhou_eight')
 print('Positive',sum(targets.rate>1.e-7))
 print(out.groupby(['menu','rural']).possible.sum())
if __name__=='__main__':run()
