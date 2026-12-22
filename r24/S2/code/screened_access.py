"""Before opening decisions, can a remaining offer reach the same residents?"""
from common import *
from check_portable import verify,close
import sys
def run(city):
 control=read(city+'_rural_controls').query('floor_fraction==0.5 and total_fraction==0.9').set_index(['rep','menu'])
 cases=read(city+'_rural_siting').set_index(['rep','menu'])
 plan=read(city+'_transfer_losses').query('standard=="rural_half"').set_index(['rep','menu'])
 rows=[]
 def action(i,choices,A,weights,den,target,B,from_set,attained):
  regions=[('Rural',-3,'sparse'),('Other',-2,'middle'),('Centre',-1,'dense')]
  sets={m:from_set(tuple(sorted(v))).freq for m,v in choices.items()}
  pool=sets['O']>0;individual=sets['D']>0
  for k,t in sets.items():
   kept=t>0
   assert not (kept&~pool).any()
   frequency=np.asarray(A[:,sorted(choices[k])].getnnz(axis=1)).reshape(-1)
   assert np.array_equal(t,frequency)
   for g,j,name in regions:
    w=weights[:,j]
    offered=w[pool].sum()
    held=w[kept].sum()
    gain=w[kept & ~individual].sum();lost=w[individual & ~kept].sum()
    original=w[individual].sum()
    close(original+gain-lost,held)
    close(np.sum(w[pool&~kept]),offered-held)
    rate=100*held/offered if offered>0 else np.nan
    solo=w[sets['O']==1].sum()
    single=w[(sets['O']==1)&kept].sum()
    assert held+4.e-5>=single and single<=solo+4.e-5
    if k in ('D','N','G','O'):
     c=cases.loc[i,k]
     for col,amt in [('pool',offered),('list',held),('only',solo),('only_kept',single)]:
      close(c[col+'_'+name],amt)
    if (i,k) in control.index and j!=-2:
     close(control.loc[(i,k),'retained_'+name],rate)
    if (i,k) in plan.index:
     assert plan.loc[(i,k),'quota']==len(choices[k])
    rows.append(dict(city=city,rep=i,group=g,menu=k,uncovered=den[j],offered=offered,listed=held,
      pct=rate,single=solo,single_kept=single,change_names=len(choices[k]-choices['D']),
      gained=gain,lost=lost,both=gain>1.e-5 and lost>1.e-5,delta=held-original))
 verify(city,'rural',callback=action)
 table=pd.DataFrame(rows)
 assert len(table)==200*3*12 and not table.duplicated(['rep','group','menu']).any()
 save(table,city+'_screened_access')
 return table

def aggregate(cities):
 all_rows=pd.concat([run(c) for c in cities],ignore_index=True)
 rows=[]
 for (c,g,k),h in all_rows.groupby(['city','group','menu'],sort=False):
  assert len(h)==200
  v=h[h.offered>0]
  rows.append(dict(city=c,group=g,menu=k,eligible=len(v),uncovered=h.uncovered.median(),offered=h.offered.median(),
   listed=h.listed.median(),retained=v.pct.median() if len(v) else np.nan,
   min_pct=v.pct.min() if len(v) else np.nan,max_pct=v.pct.max() if len(v) else np.nan,
   no_option=(h.listed<=0).sum(),names=h.change_names.median(),more=(h.delta>1e-5).sum(),less=(h.delta< -1e-5).sum(),
   both=h.both.sum(),gained=h.gained.median(),lost=h.lost.median(),delta=h.delta.median()))
 tab=pd.DataFrame(rows)
 save(tab,'municipal_retention')
 print(tab[tab.menu.isin(['G','D','N','SD','locality'])&tab.group.ne('Other')].pivot(index=['city','group'],columns='menu',values='retained').round(2))
if __name__=='__main__':aggregate(sys.argv[1:] or list(META))
