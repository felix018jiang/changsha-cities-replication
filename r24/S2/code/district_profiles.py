"""Reconstruct the same eligibility sets and joint district-by-settlement denominators."""
from common import *
from check_portable import verify,close,decode
from check_settlement import check
from scipy.sparse import load_npz
import sys
def layer(city,tag):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 stem=city+'_'+tag
 x=np.load(root/(stem+'_strata.npz'))['mass']
 assert np.isfinite(x).all() and (x>=0).all()
 fields=np.load(root/(stem+'.npz'))['mass']
 np.testing.assert_allclose(x.sum(1),fields[:,-3:],rtol=1.e-10,atol=1.e-5)
 np.testing.assert_allclose(x.sum(2),fields[:,:-3],rtol=1.e-10,atol=1.e-5)
 A=load_npz(root/(stem+'_cover.npz'))
 return x,A

def coverage(city):
 rows=[];sums=[]
 for tag,metres in [('rural',720),('rural960',960)]:
  x,A=layer(city,tag)
  total=x.sum(0);covered=x[A.getnnz(axis=1)>0].sum(0)
  rural=total[:,0];urban=total[:,-1];both=np.minimum(rural,urban)>0
  pc=prop(covered,total)
  code=np.minimum(rural,urban)*both
  delta=pc[:,2]-pc[:,0]
  for g in range(len(total)):
   rows.append(dict(city=city,metres=metres,district='D%02d'%(g+1),rural=rural[g],centre=urban[g],other=total[g,1],
     reached_rural=covered[g,0],reached_centre=covered[g,2],reached_other=covered[g,1],
     rural_rate=pc[g,0],centre_rate=pc[g,2],difference=delta[g],common=code[g]))
  if both.any():joint=np.average(pc[both][:,[0,2]],axis=0,weights=code[both])
  else:joint=np.array([np.nan,np.nan])
  large=code>=1000
  sums.append(dict(city=city,metres=metres,areas=len(both),both=both.sum(),centre=(delta>1.e-7).sum(),
    rural=(delta< -1.e-7).sum(),equal=(abs(delta)<=1.e-7).sum(),matched=code.sum(),rural_rate=joint[0],centre_rate=joint[1],
    difference=joint[1]-joint[0],large=large.sum(),large_centre=(large&(delta>1.e-7)).sum(),
    large_equal=(large&(abs(delta)<=1.e-7)).sum()))
 save(pd.DataFrame(rows),city+'_internal_reach');save(pd.DataFrame(sums),city+'_internal_balance')
 print(pd.DataFrame(sums).round(3).to_string(index=False))

def iterate(city,take):
 if city=='Circles':
  source=read('smod_joint').set_index(['rep','menu'])
  def local(rep,pool,lists,foot,ind,home,p,den,rural,quota,T,floor,actual):
   if floor<=1e-7:return
   X=(p*ind)[:,None]*(home[:,None]==np.arange(7))
   U=(rural*ind)[:,None]*(home[:,None]==np.arange(7))
   for k,key in [('O','open'),('N','nominated')]:
    a=source.loc[rep,key]
    close(a.threshold,floor);close(a.total_t,T);close(a.den,U.sum())
    if a.original:
     take(city,720,rep,k,foot,sorted(lists[key]),X,U,46,T,floor,True,a.extra_possible)
  check(local)
  return
 for tag,metres in [('rural',720),('rural960',960)]:
  x,cover=layer(city,tag)
  z=read(city+'_transfer_losses' if metres==720 else city+'_policy_losses')
  if metres==720:
   baseline=z[z.standard.eq('district_half')].set_index(['rep','menu'])
   z=z[z.standard.eq('rural_half')]
  z=z.set_index(['rep','menu'])
  def work(rep,choices,A,weights,den,target,B,output,attained):
   if not target.positive_floor:return
   gap=weights.sum(1)>0
   X=weights[:,:-3]
   U=x[:,:,0]*gap[:,None]
   close(U.sum(),den[-3])
   np.testing.assert_allclose(U.sum(1),weights[:,-3],rtol=1.e-10,atol=1.e-5)
   for k in ['O','N','SD']:
    q=z.loc[rep,k]
    two=bool(baseline.loc[rep,k].initial) if metres==720 else False
    three=bool(q.initial)
    assert q.positive and (metres==960 or two or not three)
    if metres==960:assert set(decode(q.list_code))==choices[k]
    if two or three:take(city,metres,rep,k,A,sorted(choices[k]),X,U,B,q.target,q.rate,two,three)
  verify(city,tag,callback=work)
if __name__=='__main__':
 for city in sys.argv[1:] or list(META):coverage(city)
