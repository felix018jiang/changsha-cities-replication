"""Separate check on rural awards by township. The fourth source contributes occurrences only."""
from common import *
def run(a):
 rows=[];coverage=[];ties=[]
 for bridge in ['strict_key','alternative_key']:
  assert a.groupby(bridge).township.nunique().max()==1
  assert not a.duplicated(['quarter',bridge]).any()
  for q0,q1 in [('2025Q4','2026Q2'),('2026Q1','2026Q3')]:
   x=a[a.quarter==q0].copy().set_index(bridge)
   y=a[a.quarter==q1].copy().set_index(bridge)
   K=int(np.floor(len(x)*155/284+.5))
   assert K==16 and len(x)==29 and x.units.notna().all()
   key=dict(key=bridge,earlier=q0,later=q1)
   full=x.index.intersection(y.index)
   for town in sorted(set(x.township)|set(y.township)):
    nm=x.index[x.township==town];other=y.index[y.township==town]
    coverage.append(dict(**key,township=town,before=len(nm),after=len(other),at_both=len(set(nm)&set(other))))
   def summary(s):
    shared=y.loc[y.index.isin(s)]
    n=shared.township.value_counts()
    loss=min(shared[shared.index!=v].township.nunique() for v in s)
    assert loss==len(n)-int((n==1).any())
    return dict(retained_labels=len(shared),retained_towns=len(n),with_multiple=(n>=2).sum(),worst_one_loss=loss,
                units_followup=shared.units.sum() if q1=='2026Q2' else None)
   from itertools import permutations,product
   sets=[list(permutations(group.index.tolist())) for _,group in x.sort_values(['units','source_order'],ascending=[False,True]).groupby('units',sort=False)]
   for tie,pattern in enumerate(product(*sets)):
    seq=[j for group in pattern for j in group]
    first=x.loc[seq].drop_duplicates('township',keep='first').index.tolist()
    for rule,order in [('Volume',seq),('Area',list(dict.fromkeys(first+seq)))]:
     which=order[:K]
     ties.append(dict(**key,rule=rule,tie=tie,k=K,**summary(which),selected=' '.join(sorted(which))))
   for reverse in [False,True]:
    rank=x.sort_values(['units','source_order'],ascending=[False,not reverse])
    first=rank.drop_duplicates('township',keep='first').index.tolist()
    noms=list(dict.fromkeys(first+rank.index.tolist()))
    for rule,order in [('Volume',rank.index.tolist()),('Area',noms)]:
     for k in range(len(first),len(rank)+1):
      which=order[:k]
      rows.append(dict(**key,reverse_ties=reverse,rule=rule,candidates=len(x),k=k,reference=k==K,
        prior_towns=x.township.nunique(),prior_selected_towns=x.loc[which].township.nunique(),
        prior_units=x.loc[which].units.sum(),later_towns=y.township.nunique(),later_sites=len(y),matched_sites=len(full),
        matched_towns=y.loc[full].township.nunique(),all_later_units=y.units.sum(min_count=1),matched_later_units=y.loc[full].units.sum(min_count=1),
        **summary(which),selected=' '.join(which)))
 b=pd.DataFrame(rows);c=pd.DataFrame(coverage)
 for _,t in b.groupby(['key','earlier','reverse_ties','rule']):
  for v in ['retained_towns','retained_labels','worst_one_loss']:assert (np.diff(t[v])>=0).all()
  assert t.iloc[-1].retained_towns==t.iloc[-1].matched_towns
 save(b,'rural_screen');save(c,'rural_townships')
 u=pd.DataFrame(ties)
 assert len(u)==96
 save(u,'rural_ties')
 a=u.groupby(['key','earlier','rule']).agg(orders=('tie','size'),selections=('selected','nunique'),min_towns=('retained_towns','min'),max_towns=('retained_towns','max'),min_units=('units_followup','min'),max_units=('units_followup','max')).reset_index()
 save(a,'rural_tie_summary')
 print(b[b.reference&~b.reverse_ties][['key','earlier','rule','prior_selected_towns','later_towns','matched_towns','retained_towns','retained_labels','with_multiple','worst_one_loss','units_followup','matched_later_units']].to_string(index=False))
 print('tie reversals',b[b.reference].groupby(['key','earlier','rule']).selected.nunique().sum()-8)
if __name__=='__main__':run(read('rural_units',D))
