"""Minimum off-list admissions before an unknown refusal. Bounds coincide when exact."""
from common import *
from withdrawals import ids,encode,data,context,splits,menus,groups,BUDGET,TOL
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import hstack,vstack,bmat,eye,csr_matrix,block_diag
import sys,time,warnings,argparse
from collections import defaultdict

def matrix(c,constraints,old):
    # All original names can be retained for free in the relaxation.
    # A separate copy of opening and coverage decisions for each known refusal.
    g=c.model
    useful=g.hit.getnnz(axis=0)>0
    u=np.flatnonzero(useful)
    v=np.flatnonzero(~old[u])
    n=len(u);m=len(v)
    H=csr_matrix(np.array([g.group(w) for w,t in constraints]))
    demand=np.array([t for w,t in constraints])
    K=csr_matrix(np.ones((1,n)))
    budget=hstack([K,csr_matrix((1,g.p))])
    opening=hstack([-g.hit[:,u],eye(g.p)])
    guarantee=hstack([csr_matrix((len(demand),n)),-H])
    admit=csr_matrix((np.ones(m),(np.arange(m),v)),shape=(m,n+g.p))
    A=vstack([budget,opening,guarantee,admit],format='csr')
    Q=vstack([csr_matrix((1+g.p+len(demand),m)),-eye(m)],format='csr')
    rhs=np.r_[BUDGET,np.zeros(g.p),-demand+1.e-7,np.zeros(m)]
    return u,v,A,Q,rhs

def master(cols,parts,loss,limit,timeout,strict=False):
    u,v,A,Q,rhs=parts
    k=len(loss);n,m=len(u),len(v);d=A.shape[1]
    cost=np.r_[np.ones(m),np.zeros(d*k)]
    integer=np.r_[np.ones(m),np.tile(np.r_[np.ones(n),np.zeros(d-n)],k)]
    M=hstack([vstack([Q]*k),block_diag([A]*k)],format='csr')
    up=np.ones(len(cost))
    for a,j in enumerate(loss):
        if isinstance(j,tuple):
            h=np.flatnonzero(np.isin(cols[u],list(j)))
            assert len(h)==len(j)
        else:
            if j<0:continue
            h=np.flatnonzero(cols[u]==j)
            assert len(h)==1
        up[m+d*a+h]=0
    rhs1=np.tile(rhs,k)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
        kw={'mip_rel_gap':0.,'mip_abs_gap':1e-9,'time_limit':timeout,'mip_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9,'presolve':not strict}
        ans=milp(cost,integrality=integer,bounds=Bounds(0,up),constraints=LinearConstraint(M,-np.inf,rhs1),options=kw)
    if ans.status==1:
        return max(0,int(np.ceil((ans.mip_dual_bound or 0.)-1e-5))),None,None
    if not ans.success and not strict:
        return master(cols,parts,loss,limit,timeout,True)
    assert ans.success,ans.message
    count=int(round(ans.fun))
    assert abs(ans.fun-count)<1.e-5 and count<=limit and abs(ans.mip_dual_bound-count)<1e-5,(count,limit,ans)
    selected=set(cols[u[v[ans.x[:m]>.5]]])
    choices=[]
    for a,j in enumerate(loss):
        js=u[ans.x[m+a*d:m+a*d+n]>.5]
        choices.append(set(cols[js]))
        if isinstance(j,tuple):assert not choices[-1].intersection(j)
        else:assert j not in choices[-1]
    return count,selected,choices

def witness(c,cols,h,floors,fixed,unavailable=None):
    allowed=np.isin(cols,list(h))&(cols!=unavailable)
    if not all(w[c.model.reach(np.flatnonzero(allowed))].sum()+TOL>=v for w,v in floors):
        return None
    try:
        js,y,val=c.model.solve(BUDGET,allowed,floor=floors,minimum=True,
              site_cost=np.isin(cols,list(fixed)).astype(float)*(BUDGET+1)+1.)
        return set(cols[js])
    except RuntimeError as e:
        if 'infeasible' not in str(e).lower():raise
        return None

def confirm(c,cols,h,floors,old,baseplans):
    plans=baseplans.copy()
    needed=set.intersection(*plans)
    def proof():
        union=set.union(*plans)
        assert union<=h
        if len(union)>c.cap:return 'overflow',plans
        return [],plans
    for turn in range(4):
        if not needed:return proof()
        w=witness(c,cols,h,floors,needed)
        assert w is not None
        if needed<=w:break
        plans.append(w)
        needed&=w
    missing=[]
    # Only names common to all witnesses may still fail.
    while needed:
        j=min(needed);needed.remove(j)
        w=witness(c,cols,h,floors,needed,j)
        if w is not None:
            plans.append(w);needed&=w
        else:
            missing.append(j)
            if len(missing)>=4:break
    return (missing,plans) if missing else proof()

def trial(i,c,cols,original,H,den,p,main,specific,upper_proof,timeout):
    rate=p.rate;target=p.target
    floors=list(zip(H,den*rate/100))+[(c.w,target)]
    old=np.isin(cols,list(original))
    upper=int(main.new_names)
    prior=bool(main.prior)
    fixed=ids(p.indispensable_ids)
    def validate(w):
        y=c.model.reach(np.flatnonzero(np.isin(cols,list(w))))
        assert len(w)<=BUDGET and w<=set(cols) and all(m[y].sum()+TOL>=q for m,q in floors)
    def conditional(gone):
        allowed=cols!=gone
        js,_,a=c.model.solve(BUDGET,allowed,floor=floors,minimum=True,site_cost=(~old).astype(float))
        validate(set(cols[js]))
        return int(round(a)),set(cols[js])
    proof='';why='';sequence=[];steps=[]
    if prior:
        assert set(specific)==fixed
        assert all(v>=1 for v in specific.values())
        bound=max(specific.values());test=min(k for k,v in specific.items() if v==bound)
        why='single';sequence=[test]
    else:
        a,nominal=conditional(-1)
        assert a==int(main.lower) and a>0
        bound=a+1;why='nominal plus one';sequence=[-1]
    last=sequence[:]
    # A binding single scenario or a nominal lower bound may already settle the answer.
    chosen=ids(main.reviewed);plans=upper_proof
    assert len(chosen)==c.cap and len(chosen-original)==upper
    assert bound<=upper
    if bound<upper:
        if prior:
            sequence=sorted(fixed,key=lambda j:(-specific[j],j))[:3]
        else:
            # A site missing from the nominal portfolio is feasible at nominal cost.
            # Include the hardest failures among that portfolio, with a small starting set.
            xloss=[]
            for j in sorted(nominal):
                a,w=conditional(j)
                xloss.append((a,j))
                if a>bound:
                    bound=a;why='single';last=[j]
                    if bound==upper:break
            sequence=[j for a,j in sorted(xloss,key=lambda z:(-z[0],z[1]))[:3]]
    if bound<upper:
        parts=matrix(c,floors,old)
        while 1:
            nxt,names,solutions=master(cols,parts,sequence,upper,timeout)
            steps.append((encode(sequence),nxt))
            if nxt>bound:
                bound=nxt;why='joint';last=sequence[:]
            assert bound<=upper
            if bound==upper or names is None:break
            assert len(names)==nxt
            for w in solutions:validate(w)
            issues,newproof=confirm(c,cols,original|names,floors,old,solutions)
            if issues=='overflow':
                print('Too many retained, using earlier upper bound.',i,flush=True);break
            if issues:
                assert not set(issues)&set(sequence)
                sequence+=issues
                continue
            union=set.union(*newproof)
            assert len(union-original)==nxt and bound==nxt
            upper=nxt
            chosen=union.copy()
            for j in np.argsort(-c.score,kind='stable'):
                if len(chosen)==c.cap:break
                if old[j]:chosen.add(cols[j])
            plans=newproof
            break
    assert len(chosen)==c.cap and len(chosen-original)==upper
    assert plans and not set.intersection(*plans)
    for w in plans:
        validate(w);assert w<=chosen
    rec=dict(lower=bound,new_names=upper,initial_bound=int(main.lower),previous_constructed=int(main.new_names),
             bound_type=why,losses=encode(last),exact=bound==upper,n_plans=len(plans),
             union=len(set.union(*plans)),reviewed=encode(chosen),n_joint=len(steps))
    return rec,plans,steps

def run(opts):
    start=time.monotonic();x=data()
    w=read('smod_weights',D).rural.values
    cols1=['rep','promise','menu']
    ref=read('withdrawal_cases',dtype={'indispensable_ids':str}).set_index(cols1)
    backup=read('backup_cases',dtype={'reviewed':str}).query('state=="revised"').set_index(cols1)
    default={z:[ids(i) for i in part.chosen] for z,part in read('backup_plans').groupby(cols1)}
    after=defaultdict(dict)
    for r in read('backup_after').itertuples():
        after[r.rep,r.promise,r.menu][int(r.missing)]=int(r.n_new)
    a=[];b=[];d=[]
    def store(where,suffix=''):
        for s,t in [('cost',a),('proof',b),('sequence',d)]:
            if len(t):save(pd.DataFrame(t),opts.menu+'_minimum_'+s+suffix,where)
    if opts.resume:
        for s,t in [('cost',a),('proof',b),('sequence',d)]:
            f=L/(opts.menu+'_minimum_'+s+'_partial.csv')
            if f.exists():
                t.extend(pd.read_csv(f,dtype={'reviewed':str,'losses':str,'chosen':str}).to_dict('records'))
    seen=set((v['rep'],v['promise']) for v in a)
    for i,h in splits():
        if not i:continue
        for tag in ['two','rural']:
            code=(i,tag,opts.menu)
            if code not in backup.index or (i,tag) in seen:continue
            c=context(x,h);cols=np.flatnonzero(h)
            menu=menus(c,c.cap)
            block,den=groups(c)
            if tag=='rural':
                use=(x.foot.getnnz(axis=1)>0)&(c.z>0)
                block=np.vstack([block,w[use]]);den=np.r_[den,w[c.z>0].sum()]
            old=set(cols[menu[opts.menu]])
            rec,plans,steps=trial(i,c,cols,old,block,den,ref.loc[code],backup.loc[code],after[code],default[code],opts.timeout)
            key=dict(rep=i,promise=tag,menu=opts.menu,prior=bool(backup.loc[code].prior))
            a.append(dict(**key,**rec));b.extend(dict(**key,step=j,chosen=encode(v)) for j,v in enumerate(plans))
            d.extend(dict(**key,step=j,losses=s,lower=lo) for j,(s,lo) in enumerate(steps))
            if len(a)%4==0 or rec['n_joint']>0:store(L,'_partial')
            print(len(a),i,tag,rec['bound_type'],rec['lower'],rec['new_names'],rec['previous_constructed'],rec['n_joint'],round(time.monotonic()-start,1),flush=True)
    assert len(a)==len(backup.loc[backup.index.get_level_values('menu')==opts.menu])
    store(R);store(L,'_partial')
    print(pd.DataFrame(a).groupby(['promise','prior']).agg({'exact':['sum','count'],'new_names':['min','median','max'],'union':'max'}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('menu',choices=['nominated','addresses','grouped'])
    p.add_argument('--timeout',type=float,default=35);p.add_argument('--resume',action='store_true')
    run(p.parse_args())
