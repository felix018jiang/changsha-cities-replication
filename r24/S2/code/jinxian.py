"""Can Jinxian alone be brought back into consideration at the same review cap?"""
from common import *
from check_portable import verify
from scipy.sparse import load_npz
from rural_first import solution,ids
from time import monotonic
def run():
 city='Nanchang';start=monotonic()
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem=city+'_rural'
 info=np.load(root/(stem+'.npz'));home=info['district']
 J=load_npz(root/(stem+'_air.npz')).astype(float)
 assert str(info['labels'][8]) in ('D09','360124') and sum(home==8)==11
 rows=[];inputs=[]
 def audit(i,menus,A,w,den,t,B,from_set,attained):
  source=menus['SD'];u=sorted(menus['O'])
  assert B==22 and len(source)==74 and len(u)==135
  county={j for j in u if home[j]==8}
  assert len(county) in (5,6) and not (county&source)
  outside=[j for j in u if home[j]!=8]
  assert (A[:,outside].T@w[:,8]).max()==0
  scores=J.T@w;walk=A.T@w[:,8];whole=scores[:,-3:].sum(1)
  rural=scores[:,-3]
  npick=int(74*den[-3]/den[-3:].sum()+.5)
  top=[j for j in sorted(u,key=lambda j:(-rural[j],j)) if rural[j]>0][:npick]
  rest=[j for j in sorted(u,key=lambda j:(-whole[j],j)) if j not in top][:74-len(top)]
  assert set(top)|set(rest)==source
  assert len(top)+22<74
  W=np.c_[w[:,:-2],w[:,-3:].sum(1)]
  demand=np.r_[den[:-2]*t.rate_required/100,t.total_required]
  flag=np.zeros((len(home),0),dtype=bool)
  assert (demand>0).all()
  sets={}
  for j in sorted(county):
   inputs.append(dict(rep=i,site=j,rural_score=rural[j],lowest_reserved=rural[top[-1]],
     total_score=whole[j],lowest_filled=whole[rest[-1]],walk_county=walk[j],air_county=scores[j,8]))
  def test(kind,n,drop,allowed):
   key=tuple(sorted(allowed))
   if key not in sets:
    z=solution(A,allowed,W,demand,flag,B)
    sets[key]=z
   z=sets[key]
   accepted=set() if z is None else set(z)
   assert accepted<=allowed
   if kind=='Flexible':
    keep=accepted|set(top)
    for j in rest:
     if len(keep)==74:break
     keep.add(j)
   else:keep=set(allowed)
   assert len(keep)==74 and keep<=allowed and accepted<=keep and set(top)<=keep
   rows.append(dict(rep=i,method=kind,added=n,omitted=drop,eligible=ids(allowed),review=ids(keep),
     reserved=len(top),county=len(county),target=t.total_required,rate=t.rate_required,
     feasible=z is not None,selected=ids(z),county_selected=len(accepted&county),county_reviewed=len(keep&county)))
  for method,x in [('Walk',walk),('Direct',scores[:,8])]:
   by=sorted(county,key=lambda j:(-x[j],j))
   for n in [1,2,3,4,len(by)]:
    test(method,n,-1,set(top+rest[:-n]+by[:n]))
  for j in [-1]+sorted(county):
   test('Flexible',-1,j,(county|source)-{j})
  if i%25==0:print(i,len(rows),round(monotonic()-start,1),flush=True)
 verify(city,'rural',callback=audit)
 a=pd.DataFrame(rows)
 save(a,'Jinxian_experiments')
 save(pd.DataFrame(inputs),'Jinxian_scores')
 summarise(a)
def summarise(a):
 rows=[]
 for method in ['Walk','Direct','Flexible']:
  b=a[(a.method==method)&(a.omitted==-1)]
  for k in ([1,2,3,4,'all'] if method!='Flexible' else ['any']):
   z=b if k=='any' else b[b.added==b.county] if k=='all' else b[b.added==k]
   assert len(z)==200
   rows.append(dict(method=method,added=k,initial=z.feasible.sum(),n=len(z)))
 c=a[a.omitted>=0].groupby('rep').feasible.all()
 rows.append(dict(method='Flexible after one county loss',added='any',initial=c.sum(),n=len(c)))
 x=pd.DataFrame(rows)
 print(x.to_string(index=False))
 save(x,'Jinxian_summary')
if __name__=='__main__':run()
