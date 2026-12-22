"""Does treating the five WEDZ matches as one group advance Wuhan's only Hannan offer?"""
from common import *
from check_portable import verify
from review_depth import orders,municipal,depth
def run():
 J,g=municipal('Wuhan')
 codes=g['locality']
 site=read('linked_locations',D).query("city=='Wuhan'").set_index('record').location
 street=read('wuhan_attendance').set_index('id').loc[site.index].street
 only=int(site.at['WH04'])
 assert len(site)==site.nunique()==5 and street.nunique()==4
 labels=site.astype(int).to_dict()
 assert street.at['WH04']=='Dongjing Subdistrict (Wuhan)'
 # The entire registered group comprises the five linked locations.
 block,=[k for k,u in enumerate(codes) if only in u]
 assert sorted(codes[block])==sorted(labels.values())
 split=[[int(site[x]) for x in u] for _,u in street.groupby(street).groups.items()]
 sub=[labels[x] for x in sorted(labels) if labels[x]!=only]
 split.sort(key=lambda w:min(x for x in labels if labels[x] in w))
 def replace(seq):return codes[:block]+seq+codes[block+1:]
 exp={'File':codes,'Alone':replace([[only],sub]),'Notice':replace(split),
      'Reverse_one':replace([sub,[only]]),'Reverse_all':replace(split[::-1])}
 base=read('Wuhan_depth',dtype={'selection':str,'order_code':str}).query("goal=='rural'").set_index(['rep','menu'])
 accepted=read('Wuhan_transfer_losses').query("standard=='rural_half' and menu=='O'").set_index('rep')
 rows=[]
 def record(i,menus,A,weights,den,t,B,op,attained):
  gate=accepted.loc[i]
  if not gate.positive:return
  assert t.rate_required>0 and only in menus['O'] and B==44 and len(menus['D'])==150
  score=(J.T@weights)[:,-3:].sum(1)
  W=np.c_[weights[:,:-3],weights[:,-3],weights[:,-3:].sum(1)]
  req=np.r_[W.sum(0)[:-1]*t.rate_required/100,t.total_required]
  active=W[:,-1]>0
  a=A[active];w=W[active]
  seen={};names={}
  for label,seq,tail in orders(score,menus['O'],exp):
   assert tail==0
   order=tuple(map(int,seq))
   rank=order.index(only)+1
   names[label]=order
   reverse={'Reverse_one':'Alone','Reverse_all':'Notice'}.get(label)
   if reverse and names[reverse]==order:continue
   orig=label in ('D','File')
   if orig and gate.initial:
    row=base.loc[(i,'D' if label=='D' else 'locality')]
    assert tuple(map(int,row.order_code.split()))==order
    seen[order]=(int(row['first']),row.selection)
   if not gate.initial:best=code=None
   elif order in seen:best,code=seen[order]
   else:
    best,low,z,ntries=depth(a,w,req,np.zeros((A.shape[1],0),bool),B,seq)
    code=' '.join(map(str,z))
    seen[order]=(best,code)
   rows.append(dict(rep=i,scheme=label,eligible=bool(gate.initial),position=rank,at_cap=bool(best and best<=150),first=best,
    last=(rank==best if best else None),order_code=' '.join(map(str,order)),selection=code))
 verify('Wuhan','rural',callback=record)
 f=pd.DataFrame(rows)
 save(f,'Wuhan_notice_cases')
 stats=[]
 d=f[f.eligible].pivot(index='rep',columns='scheme',values='first')
 for u in ['D','File','Alone','Notice']:
  a=f[(f.scheme==u)&f.eligible]
  for v in ['D','File']:
   diff=d[u]-d[v]
   stats.append(dict(scheme=u,reference=v,n=len(a),first=a['first'].median(),earlier=(diff<0).sum(),
    later=(diff>0).sum(),equal=(diff==0).sum(),paired=diff.median(),min_shift=diff.min(),max_shift=diff.max(),
    rank=a.position.median(),last=a['last'].sum(),at_cap=a.at_cap.sum(),rank_at_cap=a.position.le(150).sum()))
 out=pd.DataFrame(stats);save(out,'Wuhan_notice_summary')
 print(f.scheme.value_counts().to_dict())
 print(out.to_string(index=False))
if __name__=='__main__':run()
