"""Minimum revisions conditional on securing exactly the unavoidable agreements."""
from common import *
from withdrawals import splits,ids,encode,data,context,menus,groups,BUDGET,TOL
from minimum import witness,matrix,master
import time,sys

def assemble(c,cols,old,floors,hard,pool,choices):
 # Find an additional exposed offer, or construct one common invitation list.
 active=pool|old
 need=set.intersection(*choices)
 assert hard<=need
 need-=hard
 while need:
  prev=len(need)
  x=witness(c,cols,active,floors,need)
  assert x is not None and hard<=x
  if not need<=x:
   need&=x
   choices.append(x)
  else:break
  assert len(need)<prev
 add=[]
 while need:
  j=min(need);need.remove(j)
  x=witness(c,cols,active,floors,need,j)
  if x is None:
   add.append(j)
   if len(add)>=3:break
  else:
   assert j not in x and hard<=x
   need&=x;choices.append(x)
 if add:return add,None
 assert set.intersection(*choices)==hard
 used=set.union(*choices)
 assert len(used)<=c.cap
 for j in np.argsort(-c.score,kind='stable'):
  if len(used)==c.cap:break
  if cols[j] in old:used.add(cols[j])
 assert len(used)==c.cap
 return [],used

def solve(c,cols,old,floors,hard,starting,current):
 mask=np.isin(cols,list(old))
 if current is not None and not starting:
  assert len(current)>0 and set.intersection(*current)==hard
  return 0,old,current,[],0
 loss=[-1] if not starting else [k for k,v in sorted(starting.items(),key=lambda x:(-x[1],x[0]))][:2]
 parts=matrix(c,floors,mask)
 limit=len(cols)
 steps=0
 while True:
  steps+=1
  assert len(set(loss))==len(loss) and not set(loss)&hard
  for timeout in (45,300,1200):
   count,extra,plans=master(cols,parts,loss,limit,timeout)
   if extra is not None:break
  if extra is None:raise RuntimeError('admission lower bound unresolved')
  assert count==len(extra) and extra.isdisjoint(old)
  assert count>=max(starting.values(),default=0)
  blocked,reviewed=assemble(c,cols,old,floors,hard,extra,plans)
  if not blocked:
   assert reviewed-old==extra
   return count,reviewed,plans,loss,steps
  loss+=blocked

def run():
 tic=time.monotonic()
 table=read('withdrawal_cases',dtype={'indispensable_ids':str}).set_index(['rep','promise','menu'])
 chosen=read('withdrawal_plans',dtype={'opened':str}).query("menu=='nominated' and status=='joint'")
 original={key:[ids(x) for x in t.opened] for key,t in chosen.groupby(['rep','promise'])}
 after=read('backup_after').query("menu=='nominated'")
 start={key:{int(v.missing):int(v.n_new) for v in f.itertuples()} for key,f in after.groupby(['rep','promise'])}
 w=read('smod_weights',D).rural.values
 d=data();rows=[];proof=[]
 def save_at(where):
  save(pd.DataFrame(rows),'firm_edits',where)
  save(pd.DataFrame(proof),'firm_plans',where)
 if '--resume' in sys.argv and (L/'firm_edits.csv').exists():
  rows.extend(read('firm_edits',L,dtype={'secure':str,'losses':str,'reviewed':str},keep_default_na=False).to_dict('records'))
  proof.extend(read('firm_plans',L,dtype={'chosen':str}).to_dict('records'))
 done={(a['rep'],a['promise']) for a in rows}
 for i,h in splits():
  if not i:continue
  for tag in ('two','rural'):
   if (i,tag) in done:continue
   q=table.loc[(i,tag,'open')]
   if not q.positive or not q.feasible or q.robust:continue
   c=context(d,h);cols=np.flatnonzero(h)
   old=set(cols[menus(c,c.cap)['nominated']])
   H,den=groups(c)
   if tag=='rural':
    use=(d.foot.getnnz(axis=1)>0)&(c.z>0)
    H=np.vstack([H,w[use]]);den=np.r_[den,w[c.z>0].sum()]
   floors=list(zip(H,den*q.rate/100))+[(c.w,q.target)]
   prior=table.loc[(i,tag,'nominated')]
   hard=ids(q.indispensable_ids)
   start0=start.get((i,tag),{})
   if prior.feasible:
    assert hard<=ids(prior.indispensable_ids) and set(start0)==ids(prior.indispensable_ids)-hard
   else:assert (i,tag) not in original
   count,new,plans,losses,steps=solve(c,cols,old,floors,hard,start0,original.get((i,tag)))
   assert set.intersection(*plans)==hard and hard<=new and new-old==set.union(*plans)-old
   assert len(new)==len(old)==c.cap and count==len(new-old)
   key=dict(rep=i,promise=tag)
   for j,s in enumerate(plans):
    assert s<=new and len(s)<=BUDGET
    covered=c.model.reach(np.flatnonzero(np.isin(cols,list(s))))
    assert all(v[covered].sum()+TOL>=t for v,t in floors)
    proof.append(dict(**key,index=j,chosen=encode(s)))
   rows.append(dict(**key,feasible=prior.feasible,unavoidable=len(hard),secure=encode(hard),
      prior_essential=prior.indispensable,missing=len(hard-old),minimum=count,reviewed=encode(new),
      plans=len(plans),losses=encode(losses),steps=steps))
   print(len(rows),i,tag,len(hard),count,steps,len(losses),round(time.monotonic()-tic,2),flush=True)
   if len(rows)%4==0:save_at(L)
 save_at(L);save_at(R)
 result=pd.DataFrame(rows)
 assert len(result)==159
 summary=result.assign(one=result.unavoidable.eq(1),same=result.minimum.eq(0),within=result.minimum.le(1)).groupby(['promise','feasible']).agg(
  n=('rep','size'),one=('one','sum'),median_essential=('unavoidable','median'),max_essential=('unavoidable','max'),
  min_edits=('minimum','min'),median_edits=('minimum','median'),max_edits=('minimum','max'),unchanged=('same','sum'),up_to_one=('within','sum')).reset_index()
 save(summary,'firm_summary')
 print(summary.to_string(index=False))
if __name__=='__main__':run()
