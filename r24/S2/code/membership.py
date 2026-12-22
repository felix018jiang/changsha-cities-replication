"""Compare multiple sponsors with one lead office for the same premises.
Group membership is the only input that changes between each pair of rankings.
"""
from common import *
from check_settlement import check,ids
from check_stability import matrix
from review_depth import orders
from rural_first import solution
from time import monotonic
def run():
 folder=OLD/'data'
 src=read('registry_720',folder,dtype={'air':str},keep_default_na=False)
 J=matrix(src.air,566)
 frames=read('recruitment_groups',D,dtype={'members':str},keep_default_na=False)
 structure={j:[ids(k) for k in z.members] for j,z in frames.groupby('mode',sort=False)}
 support=set(u for t in structure['shared'] for u in t)
 for tag in ['grid','buffer']:
  structure[tag+'_same']=[tuple(u for u in t if u in support) for t in structure[tag]]
 assert len(support)==558
 cal={l:read(l+'_ceilings').set_index('rep') for l in ['M','Z']}
 ref=read('joint_benchmarks',OLD/'results').query("series=='filled'").set_index('rep')
 rows=[];changes=[];start=monotonic()
 def seen(i,pool,menus,A,ind,home,p,den,rural,quota,T,floor,actual):
  mclosed=np.ones(566,int);mclosed[pool]=0
  broader=(A@mclosed)==0
  for group,label in [('Z','original'),('Z','fixed'),('M','fixed')]:
   given=label=='original'
   step=ind if group=='Z' else broader
   keep=step&(A.getnnz(axis=1)>0)
   weight=p*step
   W=np.c_[np.eye(7)[home]*weight[:,None],rural*step,weight]
   w=W[keep];q=A[keep];score=J.T@weight
   c=cal[group].loc[i]
   goal=T if given else .9*c.total
   r=floor if given else .5*c.rate
   cap=quota if given else 155
   outcome={}
   links=score*0
   candidates=np.asarray(pool)
   links[pool]=(q[:,pool].T@w[:,-1])
   req=np.r_[W.sum(0)[:-1]*r/100,goal]
   pair=req.copy();pair[-2]=0.
   flags=np.zeros((566,0),bool)
   cache={}
   choice={}
   def fixed_order():
    val=np.array([max((score[j] for j in u if j in menus['open']),default=-1) for u in structure['shared']])
    position=np.argsort(np.argsort(-val,kind='stable'))
    rank=np.full(len(score),len(position),int)
    for t,b in enumerate(structure['lead']):rank[list(b)]=position[t]
    seq=candidates[np.lexsort((candidates,-score[candidates],rank[candidates]))]
    return 'prior',seq,int((rank[seq]==len(position)).sum())
   for key,order,tail in [*orders(score,menus['open'],structure),fixed_order()]:
    chosen=order[:cap]
    s=tuple(sorted(chosen))
    assert len(order)-tail>=cap
    if given and key in ['D','shared']:assert set(s)==menus['grouped' if key=='shared' else 'addresses']
    valid=q[:,chosen].getnnz(axis=1)>0
    outcome[key]=valid;choice[key]=set(s)
    gains=w[valid].sum(0)
    if s not in cache:
     selected=solution(q,chosen,w,pair,flags,46)
     extra=solution(q,chosen,w,req,flags,46) if selected is not None else None
     cache[s]=(selected,extra)
    selected,extra=cache[s]
    def code(x):
     return ' '.join(map(str,sorted(x))) if x is not None else ''
    duplicate=links[chosen].sum()-gains[-1]
    assert duplicate>-1.e-5
    rows.append(dict(population=group,standard=label,rep=i,conflict=ref.loc[i].higher_B_total_lower_floor,
      positive=r>1.e-7,menu=key,reviewed=cap,total=goal,rate=r,reachable=gains[-1],rural=gains[-2],
      active=(links[chosen]>0).sum(),duplicate=max(0.,duplicate),lowest=100*(gains[:-2]/W.sum(0)[:-2]).min(),
      reaches_total=gains[-1]+1.e-6>=goal,reaches_district=(gains[:-2]+1.e-6>=req[:-2]).all(),
      two=selected is not None,three=extra is not None,review=code(s),pair=code(selected),triple=code(extra)))
   for new,old in [('lead','shared'),('grid','buffer'),('grid_same','buffer_same'),('grid','lead'),('buffer','shared'),('D','lead'),('prior','shared'),('lead','prior')]:
    a=outcome[new]&~outcome[old];b=outcome[old]&~outcome[new]
    changes.append(dict(population=group,standard=label,rep=i,new=new,old=old,
     exchanged=len(choice[new]-choice[old]),gains=w[a,-1].sum(),losses=w[b,-1].sum(),
     rural_up=w[a,-2].sum(),rural_down=w[b,-2].sum(),net=w[a,-1].sum()-w[b,-1].sum()))
  if i%10==0:print(i,len(rows),round(monotonic()-start,1),flush=True)
 check(seen)
 f=pd.DataFrame(rows)
 assert len(f)==4800 and len(changes)==4800
 save(f,'membership_cases')
 save(pd.DataFrame(changes),'membership_changes')
 print(f[f.conflict&f.positive].groupby(['standard','population','menu'])[['two','three']].sum().to_string())
if __name__=='__main__':run()
