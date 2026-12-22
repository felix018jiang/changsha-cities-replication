"""Verify each order, portfolio, and shorter-prefix impossibility for the Wuhan notice experiment."""
from common import *
from check_portable import verify
from independent_bound import one
from scipy.sparse import load_npz
from collections import defaultdict
def run():
 f=read('Wuhan_notice_cases',dtype={'selection':str,'order_code':str}).set_index(['rep','scheme'])
 assert f.index.is_unique and set(f.index.get_level_values(1))=={'D','File','Alone','Notice'}
 ref=read('Wuhan_transfer_losses').query("standard=='rural_half' and menu=='O'").set_index('rep')
 assert set(f.index.get_level_values(0))==set(ref.index[ref.positive])
 u=read('coordination_units',D).query("city=='Wuhan'").set_index('site').unit.to_dict()
 src=read('linked_locations',D).query("city=='Wuhan'").set_index('record')
 assert src.members.eq(1).all()
 origins=src.location.astype(int).to_dict()
 records=read('wuhan_attendance').set_index('id').loc[list(origins)]
 assert records.street.to_dict()==dict(WH04='Dongjing Subdistrict (Wuhan)',WH07='Junshan',WH10='Junshan',WH13='Zhuankou',WH15='Zhuanyang')
 j=origins['WH04'];area=int(src.at['WH04','region_index'])
 assert {n for n in u if u[n]==u[j]}==set(origins.values())
 # Three assignments of sub-units taken directly from the notice rows.
 code={n:int(k[2:]) for k,n in origins.items()}
 parts={'File':{},'Alone':{n:(0 if n==j else 1) for n in code},
        'Notice':{n:min([code[o] for a,o in origins.items() if records.at[k,'street']==records.at[a,'street']]) for k,n in origins.items()}}
 root=V/'profiles' if (V/'profiles').exists() else D/'profiles'
 J=load_npz(root/'Wuhan_rural_air.npz').astype(float)
 certificate=[]
 def audit(i,choices,A,mass,den,t,B,measure,test):
  if not ref.at[i,'positive']:return
  slots=choices['O']
  assert t.rate_required>0 and j in slots
  # There is one address with a positive walking contribution to this district.
  assert np.flatnonzero(A.T@mass[:,area]).tolist()==[j]
  wt=np.c_[mass[:,:-3],mass[:,-3],mass[:,-3:].sum(axis=1)]
  req=np.r_[den[:-2]*t.rate_required*.01,t.total_required]
  score=(J.T@mass)[:,-3:].sum(axis=1)
  rank=sorted(slots,key=lambda v:(-score[v],v))
  orders={'D':rank}
  for label,extra in parts.items():
   blocks=defaultdict(list)
   for v in rank:blocks[(u[v],extra.get(v,0))].append(v)
   def build(sign):
    order=sorted(blocks,key=lambda a:(-score[blocks[a][0]],a[0],sign*a[1]))
    return [x for key in order for x in blocks[key]]
   seq=build(1)
   assert seq==build(-1)
   orders[label]=seq
  for label,seq in orders.items():
   h=f.loc[(i,label)]
   assert seq==list(map(int,h.order_code.split()))
   if label=='D':assert set(seq[:150])==choices['D']
   if label=='File':assert set(seq[:150])==choices['locality']
   assert len(seq)==len(slots) and h.position==seq.index(j)+1
   assert h.eligible==ref.at[i,'initial']
   if h.eligible:
    k=int(h['first'])
    assert h.position<=k and h.at_cap==(k<=150) and h['last']==(h.position==k)
    picked=tuple(sorted(map(int,h.selection.split())))
    assert len(picked)==len(set(picked))<=B
    assert j in picked and set(picked)<=set(seq[:k]) and seq[k-1] in picked
    v=measure(picked)
    assert v.total+2.e-5>=req[-1] and min(v.district,v.sub)+3.e-7>=t.rate_required
    how,bound=one(A,seq[:k-1],wt,req,B)
    if k==h.position:assert bound<1.e-10
   else:
    assert pd.isna(h.selection) and pd.isna(h['first']) and not h.at_cap
    k=v=None
    how,bound=one(A,seq,wt,req,B)
   certificate.append(dict(rep=i,scheme=label,first=k,check=how,upper=bound,
      total=v.total if v else None,district=v.district if v else None,rural=v.sub if v else None))
 verify('Wuhan','rural',callback=audit)
 q=pd.DataFrame(certificate)
 assert len(q)==len(f) and not f.at_cap.any()
 d=q.pivot(index='rep',columns='scheme',values='first').dropna()
 assert len(d)==96 and d.Notice.equals(d.Alone)
 sm=read('Wuhan_notice_summary')
 assert len(sm)==8 and not sm.duplicated(['reference','scheme']).any()
 pos=f.position.unstack().loc[d.index]
 for v in sm.itertuples():
  n=d[v.scheme];p=pos[v.scheme];dif=n-d[v.reference]
  assert (v.n,v.first,v.earlier,v.later,v.equal)==(len(n),n.median(),(dif<0).sum(),(dif>0).sum(),(dif==0).sum())
  assert (v.paired,v.min_shift,v.max_shift)==(dif.median(),dif.min(),dif.max())
  assert (v.rank,v.last,v.at_cap,v.rank_at_cap)==(p.median(),(p==n).sum(),(n<=150).sum(),(p<=150).sum())
 save(q,'Wuhan_notice_audit')
 print('Verified',len(q),'orders and',len(d),'paired successes',q.check.value_counts().to_dict())
if __name__=='__main__':run()
