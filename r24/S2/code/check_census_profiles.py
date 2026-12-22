"""Validate population alternatives and the invariants of matched comparisons."""
from common import *
from check_portable import verify
from scipy.sparse import load_npz
import sys
def demographic():
 y=read('hunan_census')
 v=read('age_census').set_index('city')
 z=read('census_context',D).set_index('city')
 np.testing.assert_array_equal(v.census_old,z.census_60plus)
 np.testing.assert_array_equal(v.census_total,z.usual_residents)
 np.testing.assert_allclose(v.old_deviation_pct,100*(v.old/v.census_old-1),atol=3.e-7)
 assert (abs(100*z.census_60plus/z.usual_residents-z.share_60plus)<.0051).all()
 for name,g in y.groupby('city'):
  u=g.set_index('group');q=['all_ages','age0_15','age16_59','age60']
  assert u.loc['All','age60']==v.at[name,'census_old']
  assert u.loc['All','all_ages']==v.at[name,'census_total']
  np.testing.assert_array_equal(u.loc['All',q],u.loc[['City','Town','Rural'],q].sum())
  np.testing.assert_array_equal(u[q[1:]].sum(axis=1),u.all_ages)
  np.testing.assert_allclose(u.older_share,100*u.age60/u.at['All','age60'],atol=1.e-8)
 n=read('Nanchang_census_areas')
 assert n.population.sum()==z.loc['Nanchang','usual_residents']
 np.testing.assert_allclose(n.approx_older,n.population*n.pct_60/100,atol=1.e-6)
 np.testing.assert_allclose(n.grid_share,100*n.grid_older/n.grid_population,atol=1.e-7)
 np.testing.assert_allclose(n.older_count_gap_pct,100*(n.grid_older/n.approx_older-1),atol=1.e-7)
 assert abs(n.grid_older.sum()-v.at['Nanchang','old'])<.0002
def run(city,spec):
 demographic()
 folder=V/'profiles' if (V/'profiles').is_dir() else D/'profiles'
 def load(variant):
  stem=city+'_'+variant
  x=np.load(folder/(stem+'.npz'),allow_pickle=False)
  return (x['mass'],x['district'],load_npz(folder/(stem+'_cover.npz')),load_npz(folder/(stem+'_air.npz')),
   read(stem+'_siting',dtype={'list_code':str}).sort_values(['rep','menu']).reset_index(drop=True))
 base,ids,A,J,first=load('rural')
 alt,pool,B,K,rows=load(spec)
 np.testing.assert_array_equal(ids,pool)
 assert (A!=B).nnz==(J!=K).nnz==0
 np.testing.assert_array_equal(first[['rep','menu','n_reviewed','openings']],rows[['rep','menu','n_reviewed','openings']])
 q=read(city+'_census_change').set_index('spec').loc[spec]
 pick=np.diff(B.indptr)>0
 assert len(q)>0 and q.districts==alt.shape[1]-3
 np.testing.assert_allclose([base[:,-3].sum(),alt[:,-3:].sum(),alt[:,-3].sum(),alt[pick,-3:].sum(),alt[pick,-3].sum()],
      [q.original_rural,q.old,q.rural,q.old_covered,q.rural_covered],rtol=1.e-10,atol=1.e-4)
 assert abs(100*q.rural_covered/q.rural-q.coverage_pct)<1.e-7
 assert 0<=q.original_intersection<=min(q.original_rural,q.rural)+.0001
 if spec=='densitymatch':
  census=read('hunan_census').query('city==@city').set_index('group')
  np.testing.assert_array_equal(base[:,:-3],alt[:,:-3])
  np.testing.assert_allclose(alt[:,-3:].sum(0)*100/q.old,census.loc[['Rural','Town','City'],'older_share'],atol=1.e-6)
  assert (rows.list_code==first.list_code).all()
  for metric in ['total_required','rate_required','denominator']:
   np.testing.assert_allclose(first[metric],rows[metric],atol=2.e-6,rtol=2.e-10)
 elif spec=='districtunion':
  assert city=='Nanchang'
  original=base.copy()
  original[:,4]+=original[:,5]
  np.testing.assert_allclose(np.delete(original,5,axis=1),alt,atol=1.e-5)
  other=rows.menu.ne('N')
  assert (rows.loc[other,'list_code']==first.loc[other,'list_code']).all()
  np.testing.assert_allclose(first.total_required,rows.total_required,atol=2.e-6,rtol=2.e-10)
 else:
  assert city=='Nanchang' and spec=='districtweights'
  n=read('Nanchang_census_areas').sort_values('code')
  official=read('age_census').set_index('city').at[city,'census_old']
  vector=official*n.approx_older.values/n.approx_older.sum()
  np.testing.assert_allclose(alt[:,:-3],base[:,:-3]*(vector/base[:,:-3].sum(0)),rtol=1.e-9,atol=1.e-6)
  np.testing.assert_allclose(alt[:,:-3].sum(0),vector,rtol=1.e-9,atol=.0001)
 verify(city,spec)
 print('Passed population and geography checks',city,spec)
if __name__=='__main__':
 if len(sys.argv)==1:demographic()
 else:run(*sys.argv[1:])
