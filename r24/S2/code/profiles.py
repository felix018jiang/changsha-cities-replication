"""Compressed opportunities for transparent cross-city comparisons. No home coordinates exported."""
from common import *
import sys,time
from collections import defaultdict
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,csr_matrix,save_npz,load_npz
from types import SimpleNamespace

SMALL=1e-5
def dist_codes(x,y,size=2000,shift=0):
 i=np.floor((np.asarray(x)-shift)/size).astype('i8');j=np.floor((np.asarray(y)-shift)/size).astype('i8')
 return i*100000+j
def zones(x,y,layout,unit,radius):
 if layout=='locality':
  uc=np.asarray(unit).astype(str)
  _,grp=np.unique(uc,return_inverse=True)
  return [np.flatnonzero(grp==a) for a in range(grp.max()+1)]
 size={'G':2000,'G1':1000,'G3':3000,'shift':2000,'buffer':2000}[layout]
 sh=1000 if layout=='shift' else 0
 base=dist_codes(x,y,size,sh)
 if layout!='buffer':return [np.flatnonzero(base==z) for z in np.unique(base)]
 keys=defaultdict(list)
 for dx in [-1,0,1]:
  for dy in [-1,0,1]:
   col=np.floor(x/size)+dx;row=np.floor(y/size)+dy
   sx=np.maximum(0,np.abs(x-(col+.5)*size)-size/2)
   sy=np.maximum(0,np.abs(y-(row+.5)*size)-size/2)
   for ix in np.flatnonzero(sx**2+sy**2<=radius**2+1e-5):
    keys[int(col[ix])*100000+int(row[ix])].append(ix)
 return [np.array(keys[k],int) for k in sorted(keys)]
def recover(name):
 dest=D/'profiles'
 with np.load(dest/(name+'.npz')) as p:args={k:p[k] for k in p.files}
 return SimpleNamespace(**args,cover=load_npz(dest/(name+'_cover.npz')),air=load_npz(dest/(name+'_air.npz')))
def draw_list(sites,seed,n=200):
 # Keep both roles in each multi-site district, varying which side takes the odd site.
 rng=np.random.default_rng(seed)
 pools=[np.flatnonzero(sites==k) for k in np.unique(sites)]
 odds=[j for j,b in enumerate(pools) if len(b)%2]
 for trial in range(1,n+1):
  extra=set(rng.permutation(odds)[:(len(odds)+1)//2])
  held=np.zeros(len(sites),bool)
  for j,b in enumerate(pools):held[rng.choice(b,len(b)//2+int(j in extra),replace=False)]=True
  assert held.sum()==(len(sites)+1)//2
  yield trial,held
def assignment(s,n):
 quota=np.full(len(s),n//len(s),int);quota[:n%len(s)]+=1
 return quota
def top(scores):
 return np.argsort(-scores,kind='stable')
def allocate(d,h,layouts,ratio=155/284,opening=46/284):
 candidates=np.flatnonzero(h)
 m=len(candidates)
 B=max(1,int(np.floor(m*opening+.5)));K=max(B,int(np.floor(m*ratio+.5)))
 gap=~(d.cover@~h)
 weight=d.mass[gap]
 den=weight.sum(axis=0)
 air=d.air[gap]
 by=(air.T@weight)[candidates]
 points=by[:,-3:].sum(1)
 order=top(points)
 D=order[:K]
 pos=np.full(len(h),-1,int);pos[candidates]=np.arange(m)
 menus=dict(D=D,O=np.arange(m))
 # Equal entitlements, common tie break on district order, replacing duplicate and zero-score nominations.
 chosen=set()
 for v,n in zip(by[:,:-3].T,assignment(den[:-3],K)):
  chosen.update(j for j in top(v)[:n] if v[j]>0)
 seats=len(chosen)
 for j in order:
  if len(chosen)==K:break
  chosen.add(j)
 menus['N']=np.array(sorted(chosen))
 for tag,blocks in layouts.items():
  chosen=set()
  ranks=[]
  for k,block in enumerate(blocks):
   ii=pos[block];ii=ii[ii>=0]
   if len(ii):ranks.append((-points[ii].max(),k,ii))
  for _,_,ii in sorted(ranks,key=lambda f:f[:2]):
   more=set(ii)-chosen
   if len(chosen)+len(more)<=K:chosen.update(more)
   else:chosen.update(sorted(more,key=lambda i:(-points[i],i))[:K-len(chosen)])
   if len(chosen)==K:break
  assert len(chosen)==K
  menus[tag]=np.array(sorted(chosen))
 assert all(len(np.unique(v))==(m if t=='O' else K) and v.min()>=0 and v.max()<m for t,v in menus.items())
 # Unreachable profiles still contribute to the denominator.
 use=gap&(np.diff(d.cover.indptr)>0)
 mat=d.cover[use][:,h]
 assert np.all(np.diff(mat.indptr)>0)
 return SimpleNamespace(den=den,mat=mat,mass=d.mass[use],candidates=candidates,K=K,B=B,menus=menus,scores=points,initial=seats)
def layout(d,name):
 if hasattr(d,'groups_'+name):
  row=getattr(d,'groups_'+name)
  ptr=getattr(d,'offset_'+name)
  return [row[i:j] for i,j in zip(ptr[:-1],ptr[1:])]
 return zones(*d.loc.T,name,d.locality,d.rad)
def ctx(city,d,layouts=('G',),n=200):
 grids={name:layout(d,name) for name in layouts}
 for trial,h in draw_list(d.district,20261217+META[city][0],n):yield trial,allocate(d,h,grids)
