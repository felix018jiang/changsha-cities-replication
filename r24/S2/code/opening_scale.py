"""Keep the invitation budget and candidate set fixed. Vary openings relative to district count."""
from common import *
from frontier import paired
from optimizer import Problem,ids,TOL,PTOL
from attain import attainable
import time,sys
rules=['O','G','D','N','SD']
def budget(b,d,q):
 one=min(max(b,d),q);two=min(max(b,2*d),q)
 return {'base':(b,b),'one':(one,one),'slack':(two,one),'two':(two,two)}
def run(city):
 t=time.monotonic()
 stem=city+'_scale_';snap=read(city+'_rural_siting').query("menu=='D'").iloc[0]
 n=read(city+'_walk_geography').query("radius==720 and scenario=='walk'").group.astype(str).str.isdigit().sum()
 B,Q=int(snap.openings),int(snap.n_reviewed);d=int(n)
 sizes=budget(B,d,Q)
 keys=[dict(city=city,condition=k,openings=b,reference=u,nominal=B,reviews=Q,districts=d)
      for k,(b,u) in sizes.items()]
 save(pd.DataFrame(keys),stem+'design')
 if max(r for r,f in sizes.values())==B:
  print('Original capacity reaches both scales',city,B,d,Q);return
 new=list(dict.fromkeys(list(sizes.values())[1:]))
 if (B,B) in new:new.remove((B,B))
 cases=[];bench=[];proofs=[]
 for i,c,h,w,ref in paired(city,'rural'):
  assert c.B==B and len(c.den)-3==d and c.K==Q
  goals={B:(ref.total_required,ref.rate_required)}
  for u in sorted({a[1] for a in new}-{B}):
   c.B=u
   model=Problem(c,'O')
   total=model.solve()
   floor=model.solve('rate')
   goals[u]=(.9*total.total,.5*floor.rate)
   assert total.total+TOL>=ref.total_at_open_max and floor.rate+PTOL>=ref.rate_at_open_maximin
   bench.append(dict(city=city,rep=i,reference=u,total=total.total,rate=floor.rate,best=total.sites,equal=floor.sites))
  old={}
  for b,u in new:
   c.B=b;T,r=goals[u];positive=r>1e-7
   for k in rules:
    model=Problem(c,k)
    allowed=set(c.candidates[c.menus[k]])
    for third in (True,False):
     key=dict(city=city,rep=i,openings=b,reference=u,menu=k,rural=third)
     left=set(allowed);count=0
     def write(first,robust,state,missing=None):
      cases.append(dict(**key,total_required=T,rate_required=r,positive=positive,initial=first,
             robust=robust,plans=count,missing=missing,status=state))
     if not positive:write(None,None,'zero floor');continue
     def use(take):
      nonlocal count,left
      js=np.flatnonzero(np.isin(c.candidates[model.sel],take))
      if len(take)>b or len(take)!=len(js):return False
      ans=model.check(js)
      if ans.total+TOL<T or ans.rate+PTOL<r or (third and ans.sparse+PTOL<r):return False
      if not left-set(take):return False
      proofs.append(dict(**key,step=count,selection=ids(take),gain=ans.total,district=ans.rate,settlement=ans.sparse))
      count+=1;left.intersection_update(take)
      if take not in old.setdefault(k,[]):old[k].append(take)
      return True
     for kind in dict.fromkeys([k,'O']):
      for p in list(old.get(kind,[])):use(p)
     while left:
      j=min(left) if count else None
      ans,state=attainable(model,r,T,third,left if count else (),j,timeout=2.)
      if state=='unresolved':ans,state=attainable(model,r,T,third,None,j,timeout=70.)
      if state=='unresolved':raise ValueError((city,i,b,u,k,j))
      if ans is None:
       write(bool(count),False,state,j);break
      assert use(tuple(map(int,ans.sites.split()))) and j not in left
     if not left:write(True,True,'survives')
  if i%25==0:print(city,i,len(cases),len(proofs),round(time.monotonic()-t,2),flush=True)
 assert len(cases)==200*len(new)*len(rules)*2
 save(pd.DataFrame(bench),stem+'benchmarks')
 save(pd.DataFrame(cases),stem+'tests')
 if proofs:save(pd.DataFrame(proofs),stem+'plans')
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
