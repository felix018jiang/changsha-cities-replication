"""Independent second bound and witness audit at the level of unmerged residential rows."""
from common import *
import sys,time,warnings
from scipy.sparse import csr_matrix,eye,vstack,hstack
from scipy.optimize import milp,Bounds,LinearConstraint,linprog
from check_settlement import ids,check

def certify(pool,old,foot,ind,home,p,den,rural,T,floor,losses,b):
    # Variables in each loss block: x_sj for all surviving sites,
    # then t_si for their residential profiles. Use one common
    # continuous admission variable per outside name. At an integer
    # solution its minimum equals max_s x_sj for that site.
    outside=sorted(set(pool)-old)
    m=len(outside)
    a=[];rhs=[];binary=[0]*m
    data=[]
    for lo in losses:
        omitted=set(lo) if isinstance(lo,tuple) else {lo}
        js=[j for j in pool if j not in omitted]
        q=foot[ind][:,js]
        has=np.diff(q.indptr)>0
        y=np.flatnonzero(ind)[has]
        d=q[has].astype(float)
        n,r=d.shape
        G=np.vstack([p[y]*(home[y]==j) for j in range(7)])
        need=den*floor/100
        if rural is not None:
            G=np.vstack([G,rural[y]])
            need=np.r_[need,rural[ind].sum()*floor/100]
        G=np.vstack([G,p[y]]);need=np.r_[need,T]
        without=[(k,outside.index(j)) for k,j in enumerate(js) if j not in old]
        l=len(without)
        X=csr_matrix((np.ones(l),(np.arange(l),[k for k,t in without])),shape=(l,r))
        Y=csr_matrix((-np.ones(l),(np.arange(l),[t for k,t in without])),shape=(l,m))
        link=hstack([Y,X,csr_matrix((l,n))])
        B=vstack([link,
                  hstack([csr_matrix((n,m)),-d,eye(n)]),
                  hstack([csr_matrix((1,m)),csr_matrix(np.ones((1,r))),csr_matrix((1,n))]),
                  hstack([csr_matrix((len(need),m+r)),-csr_matrix(G)])],format='csr')
        data.append((len(binary),B))
        rhs.extend([0.]*(l+n)+[46.]+list(-need+1.e-7))
        binary.extend([1]*r+[0]*n)
    for start,B in data:
        k=B.shape[0]
        a.append(hstack([B[:,:m],csr_matrix((k,start-m)),B[:,m:],csr_matrix((k,len(binary)-start-B.shape[1]+m))]))
    A=vstack(a,format='csr')
    v=np.r_[np.ones(m),np.zeros(len(binary)-m)]
    rhs=np.array(rhs)
    lp=linprog(v,A_ub=A,b_ub=rhs,bounds=(0.,1.),method='highs')
    assert lp.success,lp.message
    u=np.minimum(0.,lp.ineqlin.marginals)
    lower=float(u@rhs+np.minimum(v-u@A,0.).sum())-1.e-6
    assert lower<=lp.fun+1.e-6
    if lower>b-1+1e-5:
        return 'LP dual',lower,lower
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        opt={'presolve':False,'mip_rel_gap':0.,'mip_abs_gap':1e-8,'mip_feasibility_tolerance':1e-9,'time_limit':60.}
        # The cost counts names, an integer. Proving that b-1 is infeasible
        # suffices. Keep each input row intact and force the common admissions
        # themselves binary in this independent form.
        capped=vstack([A,csr_matrix(v[None,:])],format='csr')
        integ=np.array(binary);integ[:m]=1
        sol=milp(np.zeros_like(v),integrality=integ,bounds=Bounds(0,1),constraints=LinearConstraint(capped,-np.inf,np.r_[rhs,b-1]),options=opt)
        if sol.status==2:return 'No smaller set',lower,float(b)
        assert sol.status in [1,4],(sol.message,b)
        opt['time_limit']=480.
        sol=milp(v,integrality=np.array(binary),bounds=Bounds(0,1),constraints=LinearConstraint(A,-np.inf,rhs),options=opt)
    assert sol.status in [0,1] and sol.mip_dual_bound is not None and sol.mip_dual_bound>b-1+1e-5,(sol.message,sol.mip_dual_bound,b)
    return 'Uncompressed MILP',lower,sol.mip_dual_bound

def run(k):
    cost=read(k+'_minimum_cost',dtype={'losses':str,'reviewed':str})
    backup=read('backup_cases').query("state=='revised' and menu==@k")
    assert not cost.duplicated(['rep','promise']).any()
    assert set(zip(cost.rep,cost.promise))==set(zip(backup.rep,backup.promise))
    witnesses={key:part.chosen.tolist() for key,part in read(k+'_minimum_proof',dtype={'chosen':str}).groupby(['rep','promise'])}
    counts=[];st=time.monotonic()
    def verify(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
        for r in cost[cost.rep==rep].itertuples():
            old=lists[k];new=set(ids(r.reviewed))
            assert len(old)==len(new)==quota and new<=set(pool)
            changes=len(new-old)
            assert changes==r.new_names and changes<=r.previous_constructed and changes>=r.lower
            assert r.exact==(changes==r.lower)
            lost=new.copy();used=set()
            qs=witnesses[rep,r.promise]
            assert len(qs)==r.n_plans
            extra=rural if r.promise=='rural' else None
            for w in qs:
                sel,gain,rate=actual(w,new)
                if extra is not None:
                    rate=min(rate,100*rural[sel].sum()/rural[ind].sum())
                assert gain>=T-3.e-5 and rate>=floor-2.e-7
                lost&=set(ids(w));used|=set(ids(w))
            assert not lost and len(used)==r.union and used-old==new-old
            ls=ids(r.losses)
            z=r.bound_type=='nominal plus one'
            assert len(ls)>0 and set(ls)<=set(pool)|{-1} and ((-1 in ls)==z)
            if z:assert r.lower>1
            tag,a,b=certify(pool,old,foot,ind,home,p,den,extra,T,floor,ls,r.lower-z)
            assert b+z<=changes+2.e-5 and b+z>r.lower-1+1.e-5
            counts.append(dict(rep=rep,promise=r.promise,menu=k,exact=r.exact,changes=changes,plans=len(qs),
                                losses=quota,bound=r.lower,proof=tag,increment=int(z),lp=a,dual=b))
            if len(counts)%5==0:
                save(pd.DataFrame(counts),k+'_minimum_verifying',L)
                print(k,len(counts),round(time.monotonic()-st,1),flush=True)
    check(verify)
    a=pd.DataFrame(counts)
    assert len(cost)==len(a) and a.plans.sum()==sum(map(len,witnesses.values()))
    print(k,a.groupby(['promise','proof']).changes.agg(['size','median','max']).to_string())
    save(a,k+'_minimum_checked')
if __name__=='__main__':
    for k in sys.argv[1:] or ['nominated','addresses','grouped']:run(k)
