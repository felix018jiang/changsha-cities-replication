"""Paired effects of assigning one office for admission or for both admission and scoring."""
from common import *
def run():
 a=read('membership_cases')
 edits=read('membership_changes')
 proofs=read('membership_checks')
 keys=['population','standard','rep','menu']
 for rural,metric in [(True,'three'),(False,'two')]:
  f=a.merge(proofs[proofs.rural==rural],on=keys,validate='1:1')
  assert len(f)==4800 and f.success.equals(f[metric])
 result=[];pairs=[]
 for label,standard,group in [('conflict','original','Z'),('positive','original','Z'),('fixed Z','fixed','Z'),('fixed M','fixed','M')]:
  z=a[(a.standard==standard)&(a.population==group)&a.positive]
  if label=='conflict':z=z[z.conflict]
  panels={k:u.set_index('rep').sort_index() for k,u in z.groupby('menu')}
  assert len(panels)==8
  for key,x in panels.items():
   assert x.index.equals(panels['shared'].index)
   assert (x.two<=x.reaches_district).all() and (x.two<=x.reaches_total).all()
   result.append(dict(comparison=label,menu=key,n=len(x),total_bound=x.reaches_total.sum(),
    district_bound=x.reaches_district.sum(),two=x.two.sum(),three=x.three.sum(),
    active=x.active.median(),duplicate=x.duplicate.median(),reach=x.reachable.median(),
    rural=x.rural.median(),worst=x.lowest.median()))
  t=edits[(edits.standard==standard)&(edits.population==group)&edits.rep.isin(z.rep)]
  for (new,old),q in t.groupby(['new','old']):
   u,v=panels[new],panels[old]
   assert q.rep.nunique()==len(u)==len(q)
   pairs.append(dict(comparison=label,new=new,old=old,n=len(u),extra=(u.two&~v.two).sum(),lost=(v.two&~u.two).sum(),
    both=(u.two&v.two).sum(),neither=(~u.two&~v.two).sum(),rural_extra=(u.three&~v.three).sum(),
    rural_lost=(v.three&~u.three).sum(),changed=q.exchanged.median(),gain=q.gains.median(),loss=q.losses.median(),net=q.net.median(),
    floor_gain=(u.reaches_district&~v.reaches_district).sum(),floor_loss=(v.reaches_district&~u.reaches_district).sum()))
 x=pd.DataFrame(result);y=pd.DataFrame(pairs)
 save(x,'membership_summary');save(y,'membership_pairs')
 print(x.pivot(index='comparison',columns='menu',values='two').to_string())
 print(y.query("comparison=='conflict'")[['new','old','extra','lost','both','neither','changed','net','floor_gain','floor_loss']].round(1).to_string(index=False))
if __name__=='__main__':run()
