"""One rural nominee per district before the ordinary nominations in each municipal territory."""
from common import *
from check_portable import verify
from district_profiles import layer
from rural_districts import unique
from scipy.sparse import vstack,hstack,csr_matrix,eye,load_npz
from scipy.optimize import milp,Bounds,LinearConstraint
from time import monotonic
import sys,warnings

def solution(A,u,W,required,flags,K):
 # Columns of flags count any benefit for the required rural subgroups.
 u=np.asarray(sorted(u),int)
 u=u[(A[:,u].T@W[:,-1])>0]
 v=flags[u].astype(float)
 if not len(u) or (v.sum(0)==0).any():return None
 keep=W[:,-1]>0;Q,Y=unique(A[keep][:,u],W[keep])
 if (Y.sum(0)+1.e-7<required).any():return None
 m,n=Q.shape
 B=hstack([csr_matrix(np.ones((1,n))),csr_matrix((1,m))])
 link=hstack([-Q,eye(m)])
 targets=hstack([csr_matrix((len(required),n)),-csr_matrix(Y.T)])
 areas=hstack([-csr_matrix(v.T),csr_matrix((v.shape[1],m))])
 C=vstack([B,link,targets,areas],format='csr')
 upper=np.r_[K,np.zeros(m),-required+1.e-7,-np.ones(v.shape[1])]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for pre in (True,False):
   a=milp(np.zeros(m+n),integrality=np.r_[np.ones(n),np.zeros(m)],bounds=Bounds(0,1),
     constraints=LinearConstraint(C,-np.inf,upper),options=dict(presolve=pre,time_limit=80.,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9,mip_rel_gap=0.))
   if a.status==2:return None
   if not a.success:continue
   js=u[a.x[:n]>.5]
   gain=W[A[:,js].getnnz(axis=1)>0].sum(0)
   if len(js)<=K and flags[js].any(0).all() and (gain+2.e-5>=required).all():return js
 raise RuntimeError('No reliable solution')

def ids(x):
 return ' '.join(map(str,sorted(x))) if x is not None else ''

def run(city):
 start=monotonic();out=[]
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 for tag,dist in [('rural',720),('rural960',960)]:
  x,_=layer(city,tag)
  air=load_npz(root/(city+'_'+tag+'_air.npz')).astype(float)
  def step(i,lists,A,weights,den,t,B,from_set,attained):
   rural=x[:,:,0]*(weights.sum(1)>0)[:,None];X=weights[:,:-3]
   g=rural.shape[1];review=len(lists['N'])
   W=np.c_[X,rural.sum(1),X.sum(1)]
   score=air.T@X
   score_all=(air.T@weights)[:,-3:].sum(1)
   near=air.T@rural;walk=A.T@rural
   u=np.array(sorted(lists['O']),int)
   positions=(u[np.argsort(-score_all[u],kind='stable')])
   rural_need=rural.sum(0)>0
   connected=walk[u].sum(0)>0
   assert not (connected&~rural_need).any()
   req=np.r_[W.sum(0)[:-1]*t.rate_required/100,t.total_required]
   citytarget=req.copy();citytarget[-2]=0.
   slots=review//g+(np.arange(g)<(review%g))
   def select(values):
    picked=np.zeros(A.shape[1],bool)
    reserved=set()
    for z,size in enumerate(slots):
     top=u[np.argsort(-score[u,z],kind='stable')]
     top=top[score[top,z]>0]
     if size and values is not None and values[u,z].max()>0:
      best=u[np.argmax(values[u,z])]
      reserved.add(best)
      top=np.r_[best,top[top!=best]]
     picked[top[:size]]=True
    picked[positions[~picked[positions]][:review-picked.sum()]]=True
    assert picked.sum()==review and reserved<=set(np.flatnonzero(picked))
    return set(np.flatnonzero(picked)),len(reserved)
   assert select(None)[0]==lists['N']
   m={'O':(set(u),0),'N':(lists['N'],0),'Direct':select(near),'Walk':select(walk)}
   base=from_set(tuple(u)).z
   for menu,(take,n) in m.items():
    got=from_set(tuple(sorted(take))).z
    retained=prop(got[-3:],base[-3:])
    kept=walk[sorted(take)].sum(0)>0
    nms=dict(city=city,distance=dist,rep=i,menu=menu,admitted=ids(take),reviews=len(take),
     changed=len(take-lists['N']) if menu!='O' else np.nan,reserved=n,present=kept.sum(),groups=rural_need.sum(),possible=connected.sum(),
     total=t.total_required,rate=t.rate_required,positive=t.positive_floor,old_rural=base[-3],old_centre=base[-1],
     kept_rural=got[-3],kept_centre=got[-1],rural=retained[0],centre=retained[-1])
    if t.positive_floor:
     none=walk[:,[]]
     two=solution(A,take,W,citytarget,none,B)
     three=solution(A,take,W,req,none,B) if two is not None else None
     cover=None
     if three is not None:
      assert connected.any()
      if np.array_equal((walk[three].sum(0)>0),connected):cover=three
      elif np.array_equal(kept,connected):cover=solution(A,take,W,req,walk[:,connected]>0,B)
     allneed=cover if np.array_equal(rural_need,connected) else None
     nms.update(two=two is not None,three=three is not None,available=cover is not None,universal=allneed is not None,
      pair=ids(two),triple=ids(three),wide=ids(cover))
    out.append(nms)
   if i%20==0:print(city,dist,i,round(monotonic()-start,1))
  verify(city,tag,callback=step)
 a=pd.DataFrame(out)
 assert len(a)==1600
 save(a,city+'_rural_first')
 print(a.groupby(['distance','menu'])[['two','three','available','universal']].sum())
if __name__=='__main__':
 for city in sys.argv[1:] or list(META):run(city)
