"""The date-field illustration is outside the 200 partitions."""
from common import *
from withdrawals import ids,encode,data,context,splits,menus,groups,BUDGET,TOL,meet
from extensions import bounds
def run():
 x=data();w=read('smod_weights',D).rural.values
 i,h=next(splits());assert i==0
 c=context(x,h);a=menus(c,c.cap)
 H,D0=groups(c)
 u=bounds(c,a['inventory'],H,D0);v=bounds(c,a['circles'],H,D0)
 T,r=max(u[0],v[0]),max(u[1],v[1])
 print(c.cap,u,v)
 cols=np.flatnonzero(h);rows=[];proofs=[]
 for tag in ['two','rural']:
  if tag=='rural':
   H=np.vstack([H,w[(x.foot.getnnz(axis=1)>0)&(c.z>0)]])
   D0=np.r_[D0,w[c.z>0].sum()]
  for k,allow in a.items():
   key=dict(menu=k,promise=tag)
   state,total,low,solution=meet(c,allow,H,D0,T,r)
   essential=[];success=state=='joint'
   if success:
    need=ids(solution)
    while need:
     z=min(need)
     status,y,rate,plan=meet(c,allow&(cols!=z),H,D0,T,r)
     assert z not in ids(plan)
     proofs.append(dict(**key,absent=z,status=status,total=y,rate=rate,chosen=plan))
     if status=='joint':need&=ids(plan)
     else:essential.append(z);need.remove(z)
   rows.append(dict(**key,T=T,r=r,state=state,total=total,rate=low,robust=success and not essential,
     essential=encode(essential),sites=solution,list_code=encode(cols[allow])))
 z=pd.DataFrame(rows);save(z,'opening_illustration');save(pd.DataFrame(proofs),'illustration_losses')
 print(z[['menu','promise','state','total','rate','robust','essential']].to_string(index=False))
if __name__=='__main__':run()
