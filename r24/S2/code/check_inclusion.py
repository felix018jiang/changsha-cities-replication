"""Verify first presence on original opportunity profiles, including a warrant for every extra opening."""
from common import *
from check_portable import verify,close,decode
from independent_bound import one
from time import monotonic
import sys

def run(city):
 stem=city+'_presence'
 data=read(stem,dtype={'weakest':str})
 rows={k:list(a.itertuples()) for k,a in data.groupby('rep')}
 assert not data.duplicated(['rep','promise','menu']).any() and len(data)==2200
 prior=read(city+'_first_gain').set_index(['rep','promise','menu'])
 proof=read(stem+'_proof',dtype={'plan':str}) if (R/(stem+'_proof.csv')).exists() else None
 ops={} if proof is None else {k:list(a.itertuples()) for k,a in proof.groupby(['rep','promise','menu'])}
 cert=[];minimum_proof=[];selections=0;start=monotonic()
 def verifycase(i,choices,A,weights,den,target,B,output,attained):
  nonlocal selections
  for record in rows[i]:
   k=record.menu
   g=record.promise
   key=i,g,k
   solution=ops.get(key,[])
   assert len(solution)==record.evidence
   assert len(choices[k])==record.review and record.cap==B
   earliest=prior.loc[key];assert earliest.state==record.original
   close(record.initial_min,earliest.joint_n)
   T=.90*target.total_at_open_max
   close(T,record.target)
   extra=g=='rural'
   mass=weights[:,:-2 if extra else -3]
   groups=mass>0
   labels=sorted(choices[k])
   matrix=A[:,labels]
   options=matrix.T@groups.astype(float)>0.
   counts=options.sum(0)
   assert counts.min()==record.min_options
   assert tuple(np.flatnonzero(counts==counts.min()))==decode(record.weakest)
   assert (counts==0).sum()==record.no_option and (counts==1).sum()==record.one_option
   weight=weights[:,-3:].sum(1)
   degree=matrix.getnnz(axis=1)
   gross=weight[degree>0].sum()
   net=gross-matrix.T@(weight*(degree==1))
   close(net.min(),record.smallest_total)
   initial=record.initial_min
   assert record.initial==(initial<=B)
   if pd.isna(initial):
    assert counts.min()==0 or gross+3.e-5<T
   else:
    witness=attained(earliest.plan,k,int(initial),T)
    assert witness.district>0 and (not extra or witness.sub>0) and len(decode(earliest.plan))==initial
    demands=np.r_[np.ones(groups.shape[1]),T]
    values=np.column_stack([groups.astype(float),weight])
    why,upper=one(A,choices[k],values,demands,int(initial)-1)
    minimum_proof.append(dict(rep=i,promise=g,menu=k,smaller_budget=int(initial)-1,method=why,bound=upper))
   assert record.robust==(record.required<=B)
   if pd.isna(record.required):
    assert not solution and not record.robust
    if record.state=='missing group':assert counts.min()==0
    elif record.state=='sole option':
     assert counts.min()==1 and not options[[j!=record.critical for j in labels]].any(0).all()
    elif record.state=='total unreachable':assert gross+3.e-5<T
    else:assert record.state=='total after loss' and net[labels.index(int(record.critical))]+3.e-5<T
    continue
   assert counts.min()>=2 and net.min()+3.e-5>=T and record.more==record.required-B
   common=choices[k].copy()
   for j,v in enumerate(solution):
    assert j==v.step
    x=attained(v.plan,k,int(record.required),T)
    assert x.district>0 and (not extra or x.sub>0)
    close(v.total,x.total);close(v.district,x.district,3e-7);close(v.rural,x.sub,3e-7)
    common&=set(decode(v.plan));selections+=1
   assert solution and not common
   assert record.required>=max(B,initial)
   if record.required>B:
    test=choices[k].copy()
    if pd.notna(record.critical):test.remove(int(record.critical))
    else:assert record.required==initial
    values=np.column_stack([groups.astype(float),weight])
    demands=np.r_[np.ones(groups.shape[1]),T]
    why,upper=one(A,test,values,demands,int(record.required)-1)
    cert.append(dict(rep=i,promise=g,menu=k,loss=record.critical,smaller_budget=record.required-1,method=why,bound=upper))
  if i%50==0:print(i,len(cert),selections,round(monotonic()-start,1),flush=True)
 verify(city,'rural',callback=verifycase)
 if cert:save(pd.DataFrame(cert),stem+'_checks')
 assert len(minimum_proof)==data.initial_min.notna().sum()
 save(pd.DataFrame(minimum_proof,columns=['rep','promise','menu','smaller_budget','method','bound']),stem+'_initial_checks')
 assert selections==data.evidence.sum() and len(cert)==(data.more>0).sum()
 dump(dict(cases=len(data),initial_minima=len(minimum_proof),plans=selections,infeasible_smaller=len(cert),omissions=int(data.required.isna().sum())),V/(stem+'.json'))
if __name__=='__main__':
 for c in sys.argv[1:]:run(c)
