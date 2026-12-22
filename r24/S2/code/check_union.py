"""Independent verification of full and single-loss unions from compressed walking profiles."""
from common import *
from scipy.sparse import load_npz
from collections import Counter
import sys
def run(city):
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 args=np.load(root/(city+'_rural.npz'))
 a=load_npz(root/(city+'_rural_cover.npz')).astype('int32')
 w=args['mass']
 labels=list(args['labels'].astype(str))
 fm=read(city+'_rural_frontier',dtype={'list_code':str})
 ls=read(city+'_transfer_losses')
 base=read(city+'_union_cases',keep_default_na=False)
 stats=read(city+'_union_summary')
 h=read(city+'_union_districts')
 assert len(base)==1400+ls.positive.sum() and len(fm)==1400 and len(ls)==4200
 assert not base.duplicated(subset=['rep','menu','goal']).any()
 groups={(r.rep,r.menu):list(map(int,r.list_code.split())) for r in fm.itertuples()}
 signals={(r.rep,r.menu,r.standard):r for r in ls.itertuples() if r.positive}
 front={(r.rep,r.menu):r for r in fm.itertuples()}
 records={(r.rep,r.menu,r.goal):r for r in base.itertuples()}
 hits=Counter();district=Counter()
 def near(a,b,tol=4.e-5):assert abs(a-b)<tol,(a,b)
 checks=0;drops=0
 for i in range(1,201):
  candidates=groups[i,'O']
  active=np.ones(a.shape[1],dtype='int32');active[candidates]=0
  m=w*(a.dot(active)==0)[:,None]
  den=m.sum(0)[:-2]
  assert (den>0).all()
  for k in ['N','D','G','O','SN','SD','RN']:
   ids=np.array(groups[i,k])
   flags=np.zeros_like(active);flags[ids]=1
   count=a.dot(flags)
   only=np.flatnonzero(count==1)
   flags[ids]=ids+1
   links=a[only].dot(flags)-1
   assert np.isin(links,ids).all()
   served=m[count!=0]
   pool=served.sum(0)
   exclusive=np.zeros((len(active),m.shape[1]))
   np.add.at(exclusive,links,m[only])
   rem=pool-exclusive[ids]
   drops+=len(ids)
   allmin=100*pool[:-2]/den
   leftmin=100*rem[:,:-2]/den
   whole=pool[-3:].sum()
   after=rem[:,-3:].sum(axis=1)
   for g in ['district_half','rural_half','rural_quarter','fixed2']:
    if g=='fixed2':
     x=front[i,k];rate=.2;initial=bool(x.success and x.rate>=rate);robust=None
    else:
     if (i,k,g) not in signals:continue
     x=signals[i,k,g];rate=x.rate;initial=bool(x.initial);robust=bool(x.robust)
    r=records[i,k,g];checks+=1
    assert r.city==city and r.review==len(ids)
    near(r.target,x.target);near(r.minimum,rate,1.e-7)
    low=allmin[:-1].min();rural=allmin[-1]
    near(r.full_total,whole);near(r.full_district,low,1.e-7);near(r.full_rural,rural,1.e-7)
    near(r.after_total,after.min());near(r.after_district,leftmin[:,:-1].min(),1.e-7);near(r.after_rural,leftmin[:,-1].min(),1.e-7)
    def line(mask):
     return ' '.join(str(s) for s,e in zip(labels,mask) if e)
    multi=g!='district_half'
    t=whole+4e-5<x.target;d=low+3e-7<rate;u=bool(multi and rural+3e-7<rate)
    assert (r.total_short,r.district_short,r.rural_short)==(t,d,u)
    assert r.zero_districts==line(allmin[:-1]==0) and r.zero_rural==(rural==0)
    assert r.short_districts==line(allmin[:-1]+3.e-7<rate)
    tt=after+4.e-5<x.target;dd=leftmin[:,:-1].min(1)+3e-7<rate;ss=(leftmin[:,-1]+3e-7<rate)&multi
    fatal=(tt|dd|ss).sum()
    assert (r.one_fatal,r.total_fatal,r.district_fatal,r.rural_fatal)==(fatal,tt.sum(),dd.sum(),ss.sum())
    assert r.affected==line(leftmin[:,:-1].min(0)+3e-7<rate)
    assert not initial or not (t or d or u)
    if initial:
     assert r.state=='success'
     assert not robust or fatal==0
    else:assert r.state==('all listed fail' if t or d or u else 'opening limit')
    if not initial or g=='fixed2':assert r.reply=='not tested'
    elif robust:assert r.reply=='protected'
    elif fatal:assert r.reply=='all remaining fail'
    else:assert r.reply=='opening limit'
    for tag,match in zip(['initial','zero','after'],[r.short_districts,r.zero_districts,r.affected if initial and g!='fixed2' else '']):
     for label in match.split():district[g,k,label,tag]+=1
    for tag,test in [('partitions',1),('success',initial),('open_more',not initial and not(t or d or u)),('union_fails',t or d or u),
      ('missing_total',t),('missing_district',d),('missing_rural',u),('district_empty',bool(r.zero_districts)),('rural_empty',rural==0)]:
     hits[g,k,tag]+=int(test)
    if g!='fixed2' and initial:
     for tag,test in [('protected',robust),('open_more_after',not robust and not fatal),('union_fragile',fatal>0),
       ('lost_total',tt.any()),('lost_district',dd.any()),('lost_rural',ss.any()),('lost_rural_alone',ss.any() and not tt.any() and not dd.any())]:
      hits[g,k,tag]+=int(test)
 assert checks==len(base)
 assert len(stats)==base.groupby(['goal','menu']).ngroups and len(h)==len(stats)*len(labels)
 for r in stats.itertuples(index=False):
  for key,num in r._asdict().items():
   if key in ['city','menu','goal']:continue
   if r.goal=='fixed2' and (key.startswith('lost_') or key in ['protected','open_more_after','union_fragile']):assert pd.isna(num)
   else:assert hits[r.goal,r.menu,key]==num,(city,r.goal,r.menu,key)
 for r in h.itertuples():
  assert r.district in labels
  for tag in ['initial','zero','after']:
   if not (tag=='after' and r.goal=='fixed2'):assert getattr(r,tag)==district[r.goal,r.menu,r.district,tag]
 save(pd.DataFrame([dict(city=city,lists=1400,omissions=drops,checks=checks)]),city+'_union_verified')
 print(city,checks,'conditions and',drops,'losses checked')
if __name__=='__main__':
 for city in sys.argv[1:] or META:run(city)
