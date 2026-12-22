"""Reopen only as many places as an attainable distribution requires.
Compare a targeted repair with simple reserved rural nominations.
"""
from common import *
from check_settlement import check,ids
from rural_districts import unique
from scipy.sparse import vstack,hstack,eye,csr_matrix
from scipy.optimize import milp,Bounds,LinearConstraint
from time import monotonic
import warnings

def plan(A,allowed,old,X,U,T,r,goal):
 # A negative goal means district and total only. A positive number adds
 # a minimum number of home districts with rural gains to all three goals.
 cols=np.array(sorted(allowed),int)
 W=np.c_[X,U.sum(1),X.sum(1)]
 demand=np.r_[W.sum(0)[:-1]*r/100,T]
 if goal<0:demand[-2]=0
 rows=W[:,-1]>0
 cols=cols[(A[:,cols].T@W[:,-1])>0]
 if not len(cols):return
 Q,Y=unique(A[rows][:,cols],W[rows])
 if (Y.sum(0)+1e-7<demand).any():return
 V=(A[:,cols].T@U[:,U.sum(0)>0])>0
 if goal>V.any(0).sum():return
 d=V.shape[1];assert d==6
 m,n=Q.shape
 cap=csr_matrix(np.r_[np.ones(n),np.zeros(m+d)][None,:])
 link=hstack([-Q,eye(m),csr_matrix((m,d))])
 floors=hstack([csr_matrix((len(demand),n)),-csr_matrix(Y.T),csr_matrix((len(demand),d))])
 attach=hstack([-csr_matrix(V.T.astype(float)),csr_matrix((d,m)),eye(d)])
 count=csr_matrix(np.r_[np.zeros(m+n),-np.ones(d)][None,:])
 C=vstack([cap,link,floors,attach,count],format='csr')
 rhs=np.r_[46,np.zeros(m),-demand+1e-7,np.zeros(d),-max(0,goal)]
 cost=np.r_[[float(u not in old) for u in cols],np.zeros(m+d)]
 integral=np.r_[np.ones(n),np.zeros(m),np.ones(d)]
 with warnings.catch_warnings():
  warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
  for pre in (True,False):
   sol=milp(cost,integrality=integral,bounds=Bounds(0,1),constraints=LinearConstraint(C,-np.inf,rhs),
     options=dict(mip_rel_gap=0.,mip_abs_gap=1e-8,time_limit=80.,presolve=pre,mip_feasibility_tolerance=1.e-9,primal_feasibility_tolerance=1.e-9))
   if sol.status==2:return
   if not sol.success:continue
   js=cols[sol.x[:n]>.5]
   use=A[:,js].getnnz(axis=1)>0
   actual=W[use].sum(0);g=(U[use].sum(0)>0).sum()
   extra=set(js)-old
   if (actual+2e-5<demand).any() or g<goal:continue
   assert len(js)<=46 and len(extra)==round(sol.fun)==round(sol.mip_dual_bound)
   return js,g,actual[-1],actual[-2],extra
 raise RuntimeError('Unresolved list')

def encode(values):return ' '.join(map(str,sorted(values)))
def run():
 start=monotonic();changes=[];tests=[]
 prior=read('nomination_choices').query('layer=="rural" and positive').set_index(['rep','k'])
 cases=read('Circles_internal_cases').query("menu=='O'").set_index('rep')
 ref=read('registry_720',OLD/'data',dtype={'air':str},keep_default_na=False)
 edges=[ids(q) for q in ref.air];idx=np.concatenate(edges).astype(int)
 direct=csr_matrix((np.ones(len(idx)),idx,np.r_[0,np.cumsum(list(map(len,edges)))]),shape=(len(edges),566))
 shares=read('targets',OLD/'data').meal_site_target.values
 def visit(rep,pool,lists,A,ind,home,p,den,rural,quota,T,floor,actual):
  if floor<=1.e-7:return
  old=lists['nominated'];assert len(old)==quota
  X=p[:,None]*ind[:,None]*np.eye(7)[home]
  U=rural[:,None]*ind[:,None]*np.eye(7)[home]
  all6=cases.loc[rep].aggregate_test and cases.loc[rep].most==6
  if cases.loc[rep].aggregate_test:
   for goal in range(1,int(cases.loc[rep].most)+1):
    selected,g,total,rural0,added=plan(A,pool,old,X,U,T,floor,goal)
    deleted=sorted(old-set(selected),reverse=True)[:len(added)]
    new=(old-set(deleted))|added
    assert len(new)==quota and set(selected)<=new
    changes.append(dict(rep=rep,minimum=goal,reviews=quota,edits=len(added),new=encode(added),dropped=encode(deleted),
     selection=encode(selected),districts=g,total=total,rural=rural0))
  raw=shares*quota;slots=raw//shares.sum()
  slots[np.argsort(-(raw%shares.sum()),kind='stable')[:quota-slots.sum()]]+=1
  places=np.asarray(pool,int)
  general=direct[:,pool].T@X
  order=np.argsort(-general.sum(1),kind='stable')
  order0=np.argsort(-general,axis=0,kind='stable')
  for name,M in [('Direct',direct),('Walk',A)]:
   local=M[:,pool].T@U
   top=np.argsort(-local,axis=0,kind='stable')
   for skip in range(4):
    if name=='Walk' and not skip:continue
    pick=np.zeros(len(pool),bool)
    for j,k in enumerate(slots):
     special=top[:min(k,skip),j];special=special[local[special,j]>0]
     regular=order0[:,j]
     keep=np.r_[special,regular[~np.isin(regular,special)]][:k]
     pick[keep[general[keep,j]>0]]=True
    pick[order[~pick[order]][:quota-pick.sum()]]=True
    cand=set(places[pick]);assert len(cand)==quota
    if name=='Direct':assert cand==set(ids(prior.loc[rep,skip].admitted))
    possible=(U[A[:,sorted(cand)].getnnz(axis=1)>0].sum(0)>0).sum()
    two=plan(A,cand,cand,X,U,T,floor,-1)
    three=plan(A,cand,cand,X,U,T,floor,1) if two and cases.loc[rep].aggregate_test else None
    wide=plan(A,cand,cand,X,U,T,floor,6) if three and all6 and possible==6 else None
    if name=='Direct':
     assert bool(two)==prior.loc[rep,skip].joint and bool(three)==prior.loc[rep,skip].settlement_joint
    tests.append(dict(rep=rep,score=name,slots=skip,edits=len(cand-old),admitted=encode(cand),potential=possible,
      two=bool(two),three=bool(three),all_six=bool(wide),pair=encode(two[0]) if two else '',triple=encode(three[0]) if three else '',spread=encode(wide[0]) if wide else ''))
  if rep%10==0:print(rep,len(changes),len(tests),round(monotonic()-start,2),flush=True)
 check(visit)
 a=pd.DataFrame(changes);b=pd.DataFrame(tests)
 assert len(a)==627 and len(b)==182*7
 save(a,'spread_edits');save(b,'spread_rules')
 print(a.groupby('minimum').edits.agg(['size','min','median','max']))
 print(b.groupby(['score','slots'])[['two','three','all_six']].sum())
if __name__=='__main__':run()
