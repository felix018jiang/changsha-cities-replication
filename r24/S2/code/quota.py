"""Sensitivity to rotation of the remainder and district shares in unmet demand."""
from common import *
from profiles import recover,draw_list,allocate,top
from reserve import add_menus
from optimizer import Problem,ids
from attain import attainable
from time import monotonic
import sys
def quota(share,k,rep,kind):
 d=len(share)
 if kind=='rotate':
  numbers=np.full(d,k//d,dtype=int)
  numbers[(np.arange(k%d)+rep-1)%d]+=1
 elif kind=='unserved':
  demand=k*share/share.sum()
  numbers=np.floor(demand).astype(int)
  numbers[top(demand-numbers)[:k-numbers.sum()]]+=1
 else:raise ValueError(kind)
 assert numbers.sum()==k
 return numbers

def calculate(city):
 d=recover(city+'_rural')
 prior=read(city+'_transfer_losses').query("menu in ['N','SN']").set_index(['rep','menu','standard'])
 results=[];st=monotonic()
 for i,h in draw_list(d.district,20261217+META[city][0]):
  c=allocate(d,h,{})
  nominal,n0=add_menus(d,h,c)
  by=(d.air[~(d.cover@~h)].T@d.mass[~(d.cover@~h)])[h]
  for base in ['N','SN']:
   fixed=top(by[:,-3])[:n0] if base=='SN' else np.array([],int)
   available=np.setdiff1d(np.arange(len(c.candidates)),fixed)
   for style in ['rotate','unserved']:
    seats=quota(c.den[:-3],c.K-len(fixed),i,style)
    select=set(fixed)
    for n,x in zip(seats,by[:,:-3].T):
     select.update(v for v in available[top(x[available])][:n] if x[v]>0)
    for v in top(c.scores):
     if len(select)==c.K:break
     select.add(v)
    assert len(select)==c.K
    c.menus['alt']=np.array(sorted(select))
    delta=len(select-set(c.menus[base]));p=Problem(c,'alt')
    for tag in ('district_half','rural_half','rural_quarter'):
     extra=tag!='district_half'
     b=prior.loc[i,base,tag]
     ok=None;op=None
     if b.positive:
      op,status=attainable(p,b.rate,b.target,extra,timeout=4.)
      if status=='unresolved':op,status=attainable(p,b.rate,b.target,extra,timeout=80.,order=True)
      assert status!='unresolved'
      ok=op is not None
      if not delta:assert ok==b.initial
     results.append(dict(rep=i,city=city,menu=base,scheme=style,standard=tag,positive=b.positive,changes=delta,
          rate=b.rate,target=b.target,initial=b.initial,attained=ok,shares=' '.join(map(str,seats)),
          list_code=ids(c.candidates[c.menus['alt']]),selected=op.sites if op else ''))
  if i%40==0:print(i,round(monotonic()-st,2),flush=True)
 t=pd.DataFrame(results);assert len(t)==2400
 save(t,city+'_quota')
 z=t[t.positive].copy()
 z['gained']=(z.attained==True)&(z.initial==False)
 z['lost']=(z.attained==False)&(z.initial==True)
 s=z.groupby(['city','menu','scheme','standard']).agg(positive=('rep','size'),before=('initial','sum'),
       after=('attained','sum'),changes=('changes','median'),gained=('gained','sum'),lost=('lost','sum')).reset_index()
 save(s,city+'_quota_summary')
 print(s.to_string(index=False))
if __name__=='__main__':
 for c in sys.argv[1:]:calculate(c)

