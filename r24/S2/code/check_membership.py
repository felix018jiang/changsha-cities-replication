"""Verify lead, shared and frozen-priority lists. Test both successes and failures."""
from common import *
from check_stability import matrix
from check_portable import decode,close
from independent_bound import one
from time import monotonic
from collections import Counter,defaultdict

def run():
 src=OLD/'data'
 rows=read('registry_720',src,dtype={'foot':str,'air':str},keep_default_na=False)
 A=matrix(rows.foot,566);J=matrix(rows.air,566)
 p=rows.weight.values
 assert not rows.meal.any()
 district=read('areas',src).set_index('circle').loc[rows.circle].district
 g=read('targets',src).district.tolist()
 ids=district.map(g.index).to_numpy()
 all_people=read('smod_weights',D)
 np.testing.assert_allclose(p,all_people.weight,rtol=0,atol=2.e-6)
 zones=read('recruitment_groups',D,keep_default_na=False,dtype={'members':str})
 blocks={k:[set(decode(v)) for v in z.members] for k,z in zones.groupby('mode')}
 shared=[set(decode(x)) for x in read('buffers_720',src,dtype={'candidates':str}).candidates]
 assert blocks['shared']==shared
 common=set.union(*shared)
 assert len(shared)==len(blocks['lead'])==400
 assert all(v<=old for v,old in zip(blocks['lead'],shared))
 assert set.union(*blocks['lead'])==common and sum(map(len,blocks['lead']))==len(common)
 geo=read('group_geography').set_index('mode')
 for key,z in blocks.items():
  c=Counter(i for w in z for i in w)
  x=geo.loc[key]
  assert len(z)==x.units and sum(v>1 for v in c.values())==x.multiple
  assert 566-len(c)==x.no_unit and max(c.values())==x.maximum and sum(c.values())==x.memberships
  assert x.max_size==max(map(len,z)) and x.used==sum(bool(k) for k in z)
  assert x.median_size==np.median([len(k) for k in z if k]) and x.median_groups==np.median(list(c.values()))
 for k in ['grid','buffer']:blocks[k+'_same']=[z&common for z in blocks[k]]
 blocks['prior']=blocks['lead']
 screen=read('membership_cases',dtype={'review':str,'pair':str,'triple':str})
 edit=read('membership_changes')
 assert len(screen)==len(edit)==4800
 keys=['population','standard','rep']
 assert not screen.duplicated(keys+['menu']).any() and not edit.duplicated(keys+['new','old']).any()
 sets={k:v for k,v in screen.groupby(keys)}
 revisions={k:v for k,v in edit.groupby(keys)}
 joint=read('joint_benchmarks',OLD/'results').query("series=='filled'").set_index('rep')
 a=read('withdrawal_cases').set_index(['rep','menu','promise'])
 cal={nm:read(nm+'_sequence',dtype={'review':str}).query("form in ['common','rural']").set_index(['rep','menu','form']) for nm in ['Z','M']}
 labels=read('strata',src)
 rng=np.random.default_rng(20261213)
 t0=monotonic();out=[];ncheck=0
 for i in range(1,201):
  pool=set(j for _,v in labels.groupby(labels.stratum.replace('Outside','outside'),sort=True) for j in rng.choice(v.index,v.field_group.sum(),replace=False))
  assert len(pool)==284
  live=np.ones(566,int);live[list(pool)]=0
  missing=A@live==0
  z=missing&~rows[['care','day','park']].astype(bool).any(axis=1).to_numpy()
  for group,tag in [('Z','original'),('Z','fixed'),('M','fixed')]:
   active=z if group=='Z' else missing
   weight=active*p
   W=np.c_[(ids[:,None]==np.arange(len(g)))*weight[:,None],active*all_people.rural.values,weight]
   den=W.sum(0)
   score=J.T@weight
   raw=tag=='original'
   j=joint.loc[i]
   if raw:Q,T,r=int(j.n_A),j.required_total,j.required_rate
   else:
    entry=cal[group].loc[i,'D155','common']
    Q,T,r=int(entry.n_review),entry.target,entry.rate
   people=sets[group,tag,i]
   catch={};kept={};tested={}
   def ordered(take):return sorted(take,key=lambda k:(-score[k],k))
   assert set(people.menu)=={'D',*blocks}
   base=(A.T@weight)>0
   for u in people.itertuples():
    k=u.menu
    if k=='D':names=set(ordered(pool)[:Q])
    else:
     score_groups=blocks['shared' if k=='prior' else k]
     rank=sorted([(-max(score[v] for v in x&pool),h) for h,x in enumerate(score_groups) if x&pool])
     names=set()
     for val,m in rank:
      names.update(ordered((blocks[k][m]&pool)-names)[:Q-len(names)])
      if len(names)==Q:break
    assert len(names)==u.reviewed==Q and set(decode(u.review))==names
    assert u.conflict==j.higher_B_total_lower_floor and u.positive==(r>1e-7)
    close(u.total,T);close(u.rate,r,3.e-7)
    count=A[:,sorted(names)].getnnz(axis=1)
    served=count>0
    counts=W[served].sum(0)
    close(counts[-1],u.reachable);close(counts[-2],u.rural)
    close(100*min(counts[:-2]/den[:-2]),u.lowest,3.e-7)
    close(u.duplicate,np.sum(weight*np.maximum(0,count-1)))
    assert base[sorted(names)].sum()==u.active
    assert u.reaches_total==(counts[-1]+1.e-6>=T)
    assert u.reaches_district==(counts[:-2]+1.e-6>=den[:-2]*r/100).all()
    catch[k]=served;kept[k]=names
    for extra,html,ok in [(False,u.pair,u.two),(True,u.triple,u.three)]:
     if raw and k in ('D','shared'):
      prior=a.loc[(i,('addresses' if k=='D' else 'grouped'),('rural' if extra else 'two'))]
      assert prior.feasible==ok
     if not raw and k in ('D','shared','grid'):
      q=cal[group].loc[(i,{'D':'D155','shared':'G155','grid':'Q155'}[k],('rural' if extra else 'common'))]
      assert set(decode(q.review))==names and q.initial==ok
     req=np.r_[den[:-1]*r/100.,T]
     if not extra:req[-2]=0.
     choice=decode(html);status='verified selection';upper=np.nan
     if ok:
      assert 1<=len(choice)<=46 and set(choice)<=names
      gain=W[A[:,list(choice)].getnnz(axis=1)>0].sum(0)
      assert np.all(gain+3.e-5>=req)
     else:
      assert not choice
      index=tuple(sorted(names)),extra
      if index not in tested:tested[index]=one(A,names,W,req,46)
      status,upper=tested[index]
     out.append(dict(population=group,standard=tag,rep=i,menu=k,rural=extra,success=ok,status=status,bound=upper))
   for e in revisions[group,tag,i].itertuples():
    plus=catch[e.new]&~catch[e.old];minus=catch[e.old]&~catch[e.new]
    assert e.exchanged==len(kept[e.new]-kept[e.old])
    for col,v,w in [(-1,e.gains,e.losses),(-2,e.rural_up,e.rural_down)]:
     close(W[plus,col].sum(),v);close(W[minus,col].sum(),w)
    close(e.net,e.gains-e.losses);ncheck+=1
  if i%25==0:print(i,len(out),round(monotonic()-t0,1),flush=True)
 assert ncheck==4800 and len(out)==9600
 proof=pd.DataFrame(out)
 save(proof,'membership_checks')
 print(proof.status.value_counts().to_dict())
if __name__=='__main__':run()
