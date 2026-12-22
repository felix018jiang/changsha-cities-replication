"""Independent re-tally of the fixed promises and their fallback portfolios.
For negative results, use the residential input rows with no deduplication.
"""
from common import *
from check_portable import decode,close
from independent_bound import one
from scipy.sparse import csr_matrix
from collections import Counter
from functools import lru_cache
import time,sys

def matrix(col,n):
    e=[decode(y) for y in col]
    return csr_matrix((np.ones(sum(map(len,e)),int),np.array([v for row in e for v in row],dtype=int),
                       np.r_[0,np.cumsum(list(map(len,e)))]),shape=(len(col),n))
def verify(tag):
    start=time.monotonic()
    control=read('extensions',OLD/'results',dtype={'site_columns':str}).query('series==@tag').set_index(['rep','menu'])
    z=read(tag+'_stability',dtype={'list_code':str})
    proof=read(tag+'_replies',dtype={'sites':str})
    tasks={(i,g,k):list(a.itertuples()) for (i,g,k),a in proof.groupby(['rep','promise','menu'])}
    ds=OLD/'data'
    station=tag=='stations'
    stem='stations' if station else 'registry_'+(tag[5:] if tag.startswith('short') else '720')
    p=read(stem,ds,keep_default_na=False,dtype={'foot':str,'air':str})
    g=read('areas',ds)
    names=read('targets',ds).district.tolist()
    d=g.set_index('circle').loc[p.circle,'district'].map(names.index).to_numpy()
    N=291 if station else 566
    a=matrix(p.foot,N)
    b=read('strata',ds)
    rng=np.random.default_rng(20261214 if tag=='pooled_matched' else 20261213)
    check=Counter();cert=[]
    terms=z.groupby('rep')
    for i,item in terms:
        if station:pool=set(range(N))
        elif tag=='pooled_matched':pool=set(rng.choice(N,284,replace=False))
        else:
            pool=set()
            for _,h in b.groupby(b.stratum.replace('Outside','outside'),sort=True):
                pool.update(rng.choice(h.index,h.field_group.sum(),replace=False))
        eligible=np.ones(N,int);eligible[list(pool)]=0
        included=(a@eligible==0)&~p.meal.astype(bool).values
        limit={'upto_one':1,'all_meal':3}.get(tag,0)
        included&=p[['care','day','park']].sum(axis=1).values<=limit
        part=p.weight.values*included
        district=np.column_stack([part*(d==j) for j in range(len(names))])
        extra=None
        if 'rural' in set(item.promise):
            q=read('smod_weights',D)
            np.testing.assert_allclose(q.weight,p.weight,rtol=0,atol=2e-6)
            extra=q.rural.values*included
        for row in item.itertuples():
            key=i,row.promise,row.menu
            local=control.loc[i,row.menu]
            assert local.reviewed==row.n_review
            close(row.total,local.required_total);close(row.rate,local.required_rate)
            allowed=set(decode(row.list_code))
            assert len(allowed)==row.n_review and allowed<=pool
            if row.menu=='open':assert allowed==pool
            if row.promise=='two':assert row.initial==(local.state=='joint')
            G=district if row.promise=='two' else np.column_stack([district,extra])
            mass=np.column_stack([G,part])
            need=np.r_[row.rate*G.sum(0)/100.,row.total]
            options=tasks[key];common=allowed.copy()
            valid=False;negative=False
            assert len(options)==row.records
            for j,pr in enumerate(options):
                assert pr.step==j and (j==0)==pd.isna(pr.absent)
                lost=set() if j==0 else {int(pr.absent)}
                assert lost<=common
                choices=set(decode(pr.sites))
                assert choices<=allowed-lost and len(choices)<=46
                if pr.status=='joint':
                    reached=(a[:,sorted(choices)].getnnz(axis=1)>0)
                    gain=mass[reached].sum(0)
                    assert np.all(gain+3.e-5>=need)
                    close(pr.total,gain[-1]);close(pr.rate,(100*gain[:-1]/G.sum(0)).min(),3e-7)
                    valid=True;common&=choices
                    check['valid_plans']+=1
                else:
                    assert j==len(options)-1
                    how,upper=one(a,allowed-lost,mass,need,46)
                    cert.append(dict(series=tag,rep=i,promise=row.promise,menu=row.menu,stage=j,
                                     absent=pr.absent,method=how,bound=upper))
                    check[how]+=1;negative=True
            assert row.initial==valid and (not negative)==row.robust
            if row.robust:assert valid and not common
            elif row.initial:assert int(row.decisive)==options[-1].absent
            check['lists']+=1
        if i%50==0:print(tag,i,round(time.monotonic()-start,2),flush=True)
    assert check['lists']==len(z)
    print(tag,dict(check),flush=True)
    dump(dict(check),V/(tag+'_stability.json'))
    if cert:save(pd.DataFrame(cert),tag+'_negative')
if __name__=='__main__':
    for tag in sys.argv[1:]:verify(tag)
