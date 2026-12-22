"""Change the first nominations while retaining existing district review shares."""
from common import *
import sys,time
sys.path.insert(0,str(OLD/'code'))
from design import data,context,splits,BUDGET,TOL,top
from extensions import groups,menus,meet
LAYERS=['wp_300','shift_300','aspect_300','wp_q10','shift_q10','aspect_q10','rural']
def allocation(shares,n):
 raw=n*shares
 slots=raw//shares.sum()
 slots+=top(raw%shares.sum(),n-int(slots.sum()))
 assert slots.sum()==n
 return slots
def local(c,score,slots,k):
 selected=np.zeros(len(c.score),bool)
 local_n=[]
 for v,u,n in zip(c.scores,score,slots):
  first=top(u,int(min(k,n)))&(u>0)
  chosen=first.copy()
  candidates=np.flatnonzero(~first)
  chosen[candidates[top(v[candidates],int(n-first.sum()))]]=True
  selected|=chosen&(v>0)
  local_n.append(first)
 initial=selected.sum()
 spare=np.flatnonzero(~selected)
 selected[spare[top(c.score[spare],int(c.cap-initial))]]=True
 assert selected.sum()==c.cap
 return selected,int(np.asarray(local_n).any(0).sum())
def join(mask):return ' '.join(map(str,np.flatnonzero(mask)))
def trial(c,rep,anchor,values,include=(0,1,2,3)):
 m=menus(c,c.cap);h,den=groups(c)
 matched=anchor.loc[rep]
 oldtotal=matched.required_total;r=matched.required_rate
 eligible=(c.d.foot.getnnz(axis=1)>0)&(c.z>0)
 slots=allocation(c.d.targets,c.cap)
 stats={}
 def base(allowed):
  key=allowed.tobytes()
  if key not in stats:stats[key]=meet(c,allowed,h,den,oldtotal,r)
  return stats[key]
 for layer in LAYERS:
  full=values[layer].values*(c.z>0)
  score=np.stack([(c.d.air.T@(full*(c.d.home==j)))[c.held] for j in range(7)])
  w=full[eligible];total=full.sum()
  assert total>0
  use=np.vstack([h,w])
  group_den=np.r_[den,total]
  others={}
  for k in include:
   al,count=local(c,score,slots,k)
   if k==0:assert np.array_equal(al,m['nominated'])
   state,v,f,js=base(al)
   ok=state=='joint'
   if k==0:assert ok==matched.nominated_joint
   code=al.tobytes()
   if code not in others:others[code]=meet(c,al,use,group_den,oldtotal,r) if ok else ('base_failed',np.nan,np.nan,'')
   state2,v2,f2,js2=others[code]
   assert not(state2=='joint' and not ok)
   if state2=='joint':assert v+TOL>=v2
   yield dict(rep=rep,layer=layer,k=k,conflict=matched.higher_B_total_lower_floor,reviewed=c.cap,reserved=count,replaced=int((al&~m['nominated']).sum()),min_rate=r,positive=r>1.e-7,target=oldtotal,subset_denom=total,joint=ok,settlement_joint=state2=='joint',state=state,extra_state=state2,total_at_floor=v,total_extra=v2,achieved_rate=f,achieved_rate_extra=f2,
     admitted=' '.join(map(str,np.flatnonzero(c.held)[al])),selected=js,selected_extra=js2)
def run():
 anchor=read('joint_benchmarks',OLD/'results').query('series=="filled"').set_index('rep')
 w1=read('settlement_weights',D);w2=read('ranked_weights',D)
 np.testing.assert_allclose(w1.weight,w2.weight)
 w3=read('smod_weights',D)
 np.testing.assert_allclose(w1.weight,w3.weight)
 values=pd.concat([w1,w2.drop(columns='weight'),w3.drop(columns='weight')],axis=1)
 d=data();start=time.monotonic()
 rows=[]
 for i,held in splits():
  if not i:continue
  c=context(d,held)
  rows+=list(trial(c,i,anchor,values))
  if i%20==0:print(i,round(time.monotonic()-start,1),flush=True)
 z=pd.DataFrame(rows)
 save(z,'nomination_choices')
 out=[]
 for layer,sub in z[z.positive].groupby('layer'):
  ori=sub[sub.k==0].set_index('rep').sort_index()
  for k,a in sub.groupby('k'):
   row=a.set_index('rep').sort_index()
   out.append(dict(layer=layer,k=k,n=len(row),reviews_changed=row.replaced.median(),base=row.joint.sum(),base_lost=(ori.joint&~row.joint).sum(),base_gained=(row.joint&~ori.joint).sum(),all_three=row.settlement_joint.sum(),gained=(row.settlement_joint&~ori.settlement_joint).sum(),lost=(ori.settlement_joint&~row.settlement_joint).sum(),med_cost_conditional=(row.total_at_floor-row.total_extra)[row.settlement_joint].median()))
 t=pd.DataFrame(out);save(t,'nomination_summary')
 print(t.round(2).to_string(index=False))
if __name__=='__main__':run()
