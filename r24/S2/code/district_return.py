"""One district check and a bounded number of new invitations after rural reservation."""
from common import *
from check_portable import verify,decode
from scipy.sparse import load_npz
from rural_first import solution,ids
from time import monotonic
import sys
def run(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem=city+'_rural'
 J=load_npz(root/(stem+'_air.npz')).astype(float)
 before=read(city+'_transfer_losses').query('standard=="rural_half" and menu=="SD"').set_index('rep')
 portfolio=read(stem+'_reserve',dtype={'three_plan':str}).query('total_fraction==.9 and menu=="SD" and floor_fraction==.5').set_index('rep')
 start=monotonic();out=[]
 def compute(i,menus,A,w,den,t,B,from_set,attained):
  ref=before.loc[i]
  if not ref.positive:return
  assert t.rate_required>0 and ref.initial==portfolio.loc[i].three
  initial=menus['SD'];Q=len(initial)
  pool=sorted(menus['O'])
  W=np.c_[w[:,:-2],w[:,:-3].sum(1)]
  req=np.r_[den[:-2]*t.rate_required/100,t.total_required]
  scores=J.T@W
  quota=int(Q*den[-3]/den[-3:].sum()+.5)
  top=[j for j in sorted(pool,key=lambda j:(-scores[j,-2],j))[:quota] if scores[j,-2]>0]
  rest=[j for j in sorted(pool,key=lambda j:(-scores[j,-1],j)) if j not in top][:Q-len(top)]
  assert set(rest+top)==initial
  def missed(choice):
   total=W[A[:,sorted(choice)].getnnz(axis=1)>0].sum(0)
   return set(np.flatnonzero(100*total[:-2]/den[:-3]+3.e-7<t.rate_required))
  lost=missed(initial)
  available=set(pool)-initial
  assert not lost or not ref.initial
  result={tuple(sorted(initial)):decode(portfolio.loc[i].three_plan) if ref.initial else None}
  flag=np.zeros((A.shape[1],0),bool)
  for method,s in [('Walk',A.T@W),('Direct',scores)]:
   additions={d:[j for j in sorted(available,key=lambda j:(-s[j,d],j)) if s[j,d]>0][:2] for d in sorted(lost)}
   for k in (1,2):
    names=list(dict.fromkeys(a[j] for j in range(k) for a in additions.values() if len(a)>j))[:len(rest)]
    changed=tuple(sorted(top+rest[:len(rest)-len(names)]+names))
    assert len(changed)==len(set(changed))==Q
    if changed not in result:result[changed]=solution(A,changed,W,req,flag,B)
    plan=result[changed]
    missing=missed(changed)
    out.append(dict(city=city,rep=i,method=method,per_district=k,review=Q,openings=B,reserved=len(top),
      total=t.total_required,rate=t.rate_required,short_before=len(lost),short_after=len(missing),
      new_short=len(missing-lost),changes=len(names),initial=bool(ref.initial),success=plan is not None,
      invited=ids(changed),selected=ids(plan)))
  if i%50==0:print(city,i,len(out),round(monotonic()-start,2),flush=True)
 verify(city,'rural',callback=compute)
 cols='city rep method per_district review openings reserved total rate short_before short_after new_short changes initial success invited selected'.split()
 a=pd.DataFrame(out,columns=cols)
 save(a,city+'_return_lists')
 rows=[]
 for method in ['Walk','Direct']:
  for n in [1,2]:
   b=a[(a.method==method)&(a.per_district==n)]
   rows.append(dict(city=city,method=method,per_district=n,cases=len(b),initial=b.initial.sum(),flagged=b.short_before.gt(0).sum(),
    revised=b.changes.gt(0).sum(),median=b.changes.median(),maximum=b.changes.max(),new_short=b.new_short.gt(0).sum(),
    success=b.success.sum(),gain=(b.success&~b.initial).sum(),loss=(b.initial&~b.success).sum()))
 x=pd.DataFrame(rows)
 print(x.to_string(index=False))
 save(x,city+'_return_summary')
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
