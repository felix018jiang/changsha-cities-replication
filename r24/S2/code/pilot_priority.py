"""How far can priority for documented living-circle communities extend in a recorded roster?"""
from common import *
from itertools import combinations
def run():
 rows=[];ties=[];groups=[];witness=[]
 x=read('wuhan_attendance').set_index('id')
 p=read('WEDZ_pilots',D,keep_default_na=False)
 names=set(' '.join(p.matched).split())
 pilots=set(p.street)
 for collapse in [False,True]:
  a=x[['street','approved_visits']].copy()
  direct=names.copy()
  if collapse:
   a.at['WH13','approved_visits']+=a.at['WH11','approved_visits']
   a=a.drop(index='WH11')
   direct.remove('WH11')
  n=len(a);k=int(155*n/284+.5)
  allsets=np.arange(1<<n)
  bits=1<<np.arange(n)
  chosen=(allsets[:,None]&bits)>0;length=chosen.sum(1)
  code=allsets[length==k]
  entries=chosen[code]
  def encode(hit):return int(bits[np.isin(a.index,list(hit))].sum())
  def show(mask):return ' '.join(a.index[chosen[int(mask)]])
  core=encode(direct)
  large=encode(a.index[a.street.isin(pilots)])
  assert core&large==core
  y=a.approved_visits.to_numpy()
  volume=entries@y
  best=int(volume.max())
  reached=entries@np.column_stack([(a.street.to_numpy()==g)&(y>0) for g in sorted(a.street.unique())]).astype(int)
  reach=(reached>0).sum(1)
  full=reach==5
  for share in (80,90,95,100):
   good=100*volume>=share*best
   yes=good&full
   orig=dict(unit='Community' if collapse else 'Outlet',n=n,k=k,threshold=share,
       best=best,minimum=(best*share+99)//100,core=len(direct),streets=int(length[large]),joint_all=yes.sum())
   assert yes.any()
   # Number of successful k-subsets inside any pool, indexed by the hash of that pool.
   counts=np.zeros(1<<n,dtype=np.int64)
   counts[code]=yes
   for j in range(n):
    paired=counts.reshape(-1,2,1<<j)
    paired[:,1]+=paired[:,0]
   for label,mask in [('Names',core),('Hosts',large)]:
    v=allsets[((allsets&mask)==mask)&(length>=k)]
    for limit in range(max(k,length[mask]),n+1):
     q=v[length[v]==limit]
     passed=counts[q]>0
     ties.append(dict(**orig,priority=label,review=limit,pools=len(q),pass_count=passed.sum(),
        min_choices=counts[q].min(),max_choices=counts[q].max(),earliest=length[v[counts[v]>0]].min(),
        latest=length[v[counts[v]==0]].max()+1 if (counts[v]==0).any() else min(length[v])))
   host=length[code&large]
   for required in (True,False):
    fixed=(code&core)==core if required else np.ones(len(code),bool)
    for nr in range(len(direct) if required else 0,k+1):
     keep=fixed&(host>=nr)
     eligible=keep&yes
     assert keep.any()
     rows.append(dict(**orig,hold_names=required,priority=nr,free=k-nr,possible=keep.sum(),maximum=volume[keep].max(),
         breadth=reach[keep].max(),volume_only=(keep&good).sum(),area_only=(keep&full).sum(),joint=eligible.sum(),
         volume_at_five=volume[keep&full].max() if (keep&full).any() else None))
     if eligible.any():
      win=np.flatnonzero(eligible)[volume[eligible].argmax()]
      witness.append(dict(**orig,hold_names=required,priority=nr,inside=host[win],selected=show(code[win]),visits=volume[win]))
   for g in combinations(sorted(a.street.unique()),3):
    broad=encode(a.index[a.street.isin(g)])
    level=min(k,int(length[broad]))
    val=length[code&broad]
    ids=(val==level)
    groups.append(dict(**orig,places='|'.join(g),observed=set(g)==pilots,group_n=length[broad],cap=level,
       best_at_cap=volume[ids].max(),max_areas=reach[ids].max(),volume=val[good].max(),area=val[full].max(),
       both=val[yes].max(),released=level-val[yes].max(),joint_at_cap=(yes&ids).sum()))
 for key,data in [('priority',rows),('depth',ties),('groups',groups),('examples',witness)]:save(pd.DataFrame(data),'pilot_'+key)
 print(pd.DataFrame(rows).query('threshold==90 and hold_names and unit=="Outlet"')[['priority','possible','maximum','breadth','joint','volume_at_five']].to_string(index=False))
 print(pd.DataFrame(ties).query('threshold==90 and unit=="Outlet"')[['priority','review','pools','pass_count','min_choices','max_choices']].to_string(index=False))
 print(pd.DataFrame(groups).query('threshold==90 and unit=="Outlet"').groupby('released').size())
if __name__=='__main__':run()
