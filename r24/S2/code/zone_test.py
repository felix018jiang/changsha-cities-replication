"""Can a successful selection include, or omit, any new access in the original Hannan polygon?"""
from common import *
from check_portable import decode,verify
from rural_first import solution,ids
from scipy.sparse import load_npz
import sys
variants=['rural','zone7','zoneouter','zonedraw']
def run(spec):
 assert spec in variants
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 nm='Wuhan_rural'
 arrays=np.load(root/(nm+'.npz'))
 prior=arrays['mass'][:,8]
 A=load_npz(root/(nm+'_cover.npz')).astype(int)
 j,=np.flatnonzero(A.T@prior>0)
 main=read('Wuhan_'+spec+'_siting',dtype={'extra_code':str}).set_index(['rep','menu'])
 rows=[]
 def one(i,menus,a,w,den,t,B,from_set,attained):
  assert (a!=A).nnz==0 and B==44
  W=np.c_[w[:,:-2],w[:,-3:].sum(1)]
  target=np.r_[den[:-2]*t.rate_required/100,t.total_required]
  present=j in menus['O']
  for k in ['G','D','N','O']:
   r=main.loc[(i,k)]
   listed=j in menus[k]
   yes=bool(t.positive_floor and r.guarantee)
   base=dict(city='Wuhan',spec=spec,rep=i,menu=k,offered=present,listed=listed,positive=t.positive_floor,eligible=yes)
   if not yes:
    rows.append(dict(**base,state='no plan' if t.positive_floor else 'zero target',includes='',excludes=''))
    continue
   start=decode(r.extra_code)
   assert len(start)>0 and set(start)<=menus[k]
   if j in start:
    plus=start
    minus=solution(a,menus[k]-{j},W,target,np.zeros((a.shape[1],0)),B)
   else:
    minus=start
    if listed:
     flags=np.zeros((a.shape[1],1),bool);flags[j]=True
     plus=solution(a,menus[k],W,target,flags,B)
    else:plus=None
   state='mandatory' if minus is None else 'impossible' if plus is None else 'optional'
   rows.append(dict(**base,state=state,includes=ids(plus),excludes=ids(minus)))
 verify('Wuhan',spec,callback=one)
 out=pd.DataFrame(rows)
 save(out,'Wuhan_'+spec+'_hannan')
 summary=[]
 for k,v in out.groupby('menu'):
  summary.append(dict(spec=spec,menu=k,positive=v.positive.sum(),offered=v.offered.sum(),success=v.eligible.sum(),
   mandatory=v.state.eq('mandatory').sum(),optional=v.state.eq('optional').sum(),impossible=v.state.eq('impossible').sum(),
   baseline=(v.eligible&~v.offered).sum(),excluded=(v.eligible&v.offered&~v.listed).sum(),
   competing=(v.eligible&v.listed&v.state.eq('impossible')).sum()))
 s=pd.DataFrame(summary)
 save(s,'Wuhan_'+spec+'_hannan_summary')
 print(s.to_string(index=False),flush=True)
if __name__=='__main__':
 for h in sys.argv[1:] or variants:run(h)
