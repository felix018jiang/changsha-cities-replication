"""Extent of district inclusion and common protection under an absolute total.
The opportunity matrix is shared with the walking standard. Random replacement is
fixed before using any access scores. Reserve rules keep the same list size.
"""
from common import *
import sys,time,warnings
from profiles import recover,allocate,draw_list,layout as grouping,top,assignment
from optimizer import Problem,TOL,PTOL,ids
from reserve import add_menus
from scipy.sparse import vstack,hstack,csr_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
def matched_random(city,i,d,h,c,count):
 # Match the actual number of reserved reviews, draw them without access scores.
 seed=[20261217,META[city][0],i,1743]
 first=np.random.default_rng(seed).choice(len(c.candidates),size=count,replace=False)
 remain=np.setdiff1d(np.arange(len(c.candidates)),first)
 gap=~(d.cover@~h)
 sc=(d.air[gap].T@d.mass[gap])[h][remain,:-3]
 shared=set()
 for x,k in zip(sc.T,assignment(c.den[:-3],c.K-count)):
  shared.update(j for j in top(x)[:k] if x[j]>0)
 for j in top(c.scores[remain]):
  if len(shared)==c.K-count:break
  shared.add(j)
 m=np.sort(np.r_[first,remain[sorted(shared)]])
 assert len(m)==c.K and len(set(m))==c.K
 c.menus['RN']=m
def paired(city,spec):
 d=recover(city+'_'+spec)
 layout={'G':grouping(d,'G')}
 ref=read(city+('_walk_siting' if spec in ('walk','rural') else '_'+spec+'_siting'),dtype={'list_code':str}).set_index(['rep','menu'])
 for i,h in draw_list(d.district,20261217+META[city][0]):
  c=allocate(d,h,layout)
  nominal,slots=add_menus(d,h,c)
  matched_random(city,i,d,h,c,slots)
  for k in ['G','N','D','O']:
   assert ids(c.candidates[c.menus[k]])==ref.loc[(i,k),'list_code'],(city,i,spec,k)
  yield i,c,nominal,slots,ref.loc[(i,'O')]
def fewest(groups):
 # Exact set-cover dynamic programme with duplicate column masks removed.
 n=groups.shape[0]
 full=(1<<n)-1
 if not groups.any(1).all():return None
 masks=((1<<np.arange(n))@groups.astype(int)).tolist()
 ids={mask:j for j,mask in enumerate(masks) if mask>0}
 rows=sorted(ids,key=lambda v:(-v.bit_count(),v))
 best={0:()}
 for block in rows:
  for x,b in list(best.items()):
   v=x|block
   if v==x:continue
   if v not in best or len(best[v])>len(b)+1:best[v]=b+(ids[block],)
 return best[full]
def solution(p,ix):
 old=p.k;p.k=len(ix)
 try:return p.check(ix)
 finally:p.k=old
def minimum(p,extra,goal):
 group=(p.incidence.T@p.w[:,:-2 if extra else -3]).T>0
 rare=group.sum(1).min()
 needed=fewest(group)
 if needed is None:return {'state':'missing group','least_positive':None,'min_plan':'','joint_n':None,'plan':'','max_possible':p.total,'min_options':rare}
 r=solution(p,needed)
 assert r.rate>0 and (not extra or r.sparse>0)
 base=dict(least_positive=len(needed),min_plan=r.sites,max_possible=p.total,min_options=rare)
 if p.total+TOL<goal:return dict(**base,state='total ceiling',joint_n=None,plan='')
 if r.total+TOL>=goal:v=r
 else:
  A=hstack([csr_matrix(-group.astype(float)),csr_matrix((len(group),p.p))])
  whole=csr_matrix(np.r_[np.zeros(p.n),-p.wgt][None,:])
  mat=vstack([p.mat,A,whole],format='csr')
  rhs=np.r_[p.n,np.zeros(p.p),-np.ones(len(group)),-goal+1e-7]
  obj=np.r_[np.ones(p.n),np.zeros(p.p)]
  with warnings.catch_warnings():
   warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
   opt={'time_limit':30,'mip_rel_gap':0.,'mip_abs_gap':1e-7,'mip_feasibility_tolerance':1e-9}
   s=milp(obj,integrality=p.integrality,bounds=Bounds(0.,1.),constraints=LinearConstraint(mat,-np.inf,rhs),options=opt)
  if not s.success:raise RuntimeError(s.message)
  js=np.flatnonzero(s.x[:p.n]>.5)
  assert abs(len(js)-s.fun)<1.e-6
  v=solution(p,js)
 n=len(v.sites.split())
 assert v.rate>0 and (not extra or v.sparse>0) and v.total+TOL>=goal and n>=len(needed)
 return dict(**base,state='included' if n<=p.c.B else 'opening cap',joint_n=n,plan=v.sites,achieved=v.total,rate=v.rate,subgroup_rate=v.sparse)
def extensive(city):
 t=time.monotonic();rows=[]
 for subset,tag in [('walk','sparse'),('rural','rural')]:
  for i,c,q,s,ref in paired(city,subset):
   for name in ['G','D','N','O','SD','SN','RN']:
    p=Problem(c,name)
    for extra in ([False,True] if subset=='walk' and name in ('G','D','N','O') else [True]):
     v=minimum(p,extra,ref.total_required)
     if name=='O' and not extra:
      assert (v['least_positive'] is not None and v['least_positive']<=c.B)==(ref.rate_at_open_maximin>0),(i,v,ref.rate_at_open_maximin)
     rows.append(dict(city=city,promise=tag if extra else 'district',rep=i,menu=name,review=len(c.menus[name]),
      openings=c.B,nominal=q if name in ['SD','SN','RN'] else 0,reserved=s if name in ['SD','SN','RN'] else 0,
      target=ref.total_required,**v,list_code=ids(c.candidates[c.menus[name]])))
   if i%25==0:
    print(city,subset,i,round(time.monotonic()-t,1),flush=True)
    save(pd.DataFrame(rows),city+'_first_gain_partial',L)
 a=pd.DataFrame(rows);assert len(a)==3600 and not a.duplicated(['promise','rep','menu']).any()
 save(a,city+'_first_gain')
 summarise(city,a)
def summarise(city,a):
 g=a.groupby(['city','promise','menu'])
 b=g.state.value_counts().unstack(fill_value=0)
 b['med_positive']=g.least_positive.median();b['med_joint']=g.joint_n.median();b['n_no_cap']=g.least_positive.count()
 b['n_at_cap']=g.least_positive.apply(lambda s:(s<=a.loc[s.index,'openings']).sum())
 out=b.reset_index()
 save(out,city+'_first_summary')
 print(out.to_string(index=False),flush=True)
if __name__=='__main__':extensive(sys.argv[1])
