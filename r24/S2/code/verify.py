"""Integrity check and offline replay for the anonymous S2 archive. Never edits the source files."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,tempfile,time
W=Path(__file__).resolve().parents[1]
ALL=['Changsha','Zhuzhou','Xiangtan','Wuhan','Nanchang']
SCENARIOS='walk rural age core decile links100 stepfree walk540 walk1500 ruralair rural1500 rural540 rurallinks100 ruralfree roadscore ruralroadscore rural960fixed rural960'.split()
TAGS='matched pooled_matched short540 short630 all_meal upto_one stations'.split()
def good(path):
 rows=(path/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
 for line in rows:
  f=path/line[66:]
  assert f.is_relative_to(path) and '..' not in Path(line[66:]).parts
  assert f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==line[:64],line[66:]
 print(path.name,len(rows),'file hashes verified',flush=True)
def replay(groups,cities):
 import numpy as np
 import pandas as pd
 if 'all' in groups:groups=['operations','changsha','municipal','ceilings']
 def run(name,*args):
  start=time.monotonic()
  print('Checking',name,*args,flush=True)
  job=subprocess.run([sys.executable,'-B','-u',str(tmp/'code'/(name+'.py')),*args],
     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd=tmp,
     env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','MKL_NUM_THREADS':'1'})
  if job.returncode:
   print(job.stdout[-3800:],flush=True)
   job.check_returncode()
  print('Passed',name,round(time.monotonic()-start,2),'s',flush=True)
 def compare(stem):
  a=pd.read_csv(W/'results'/(stem+'.csv'))
  b=pd.read_csv(tmp/'results'/(stem+'.csv'))
  if stem.startswith('municipal_'):
   a=a[a.city.isin(cities)].reset_index(drop=True)
  pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1.e-6,rtol=2.e-9,check_exact=False)
 if set(groups)&{'changsha','operations'}:good(W.parent/'S1')
 with tempfile.TemporaryDirectory(dir=W.parent,prefix='s2_check_') as directory:
  tmp=Path(directory)
  for name in ['code','data','results','review']:
   shutil.copytree(W/name,tmp/name)
  if 'notice' in groups or ('municipal' in groups and 'Wuhan' in cities):
   run('notice_group')
   run('check_notice_group')
   for k in ('cases','summary','audit'):compare('Wuhan_notice_'+k)
  if 'institutions' in groups or 'operations' in groups:
   run('check_institutional')
  if 'operations' in groups:
   run('rural_group')
   for tag in ['summary','ties','frontier','visibility']:compare('township_'+tag)
   run('check_pilot')
   run('linked_walks')
   run('check_linked_walks')
   for name in ['linked_walks','linked_losses','linked_outcomes']:compare(name)
  if 'changsha' in groups:
   run('check_settlement','--prove')
   run('check_exposure')
   run('check_minimum')
   run('check_districts','Circles')
   run('check_spread')
   run('check_spread_rule')
   run('check_depth','Circles')
   run('depth_summary','Circles')
   compare('Circles_depth_summary')
   run('coordination','Circles')
   run('check_coordination','Circles')
   for tag in ['cases','summary']:compare('Circles_contact_'+tag)
   compare('spread_rule_summary')
   compare('spread_edit_summary')
   run('district_summary','Circles')
   for file in ['Circles_internal_summary','spread_summary','spread_paired','spread_overlap']:compare(file)
   run('check_firm')
   run('participation')
   compare('firm_levels')
   compare('participation_links')
   run('check_stability',*TAGS)
   run('check_pairs')
   run('check_pair_revision')
   run('check_supply')
   run('check_supply_revision')
   run('check_market','Circles')
   run('check_common_screen')
   run('check_calibrate','Z','M')
   run('check_proxy')
   run('proxy_hosts')
   for k in ['proxy_host_goals','proxy_hosts','proxy_host_repair']:compare(k)
   run('check_membership')
   run('membership_summary')
   for label in ['summary','pairs']:compare('membership_'+label)
  if 'municipal' in groups:
   run('locality_gaps')
   for name in ['locality_gaps','locality_districts']:compare(name)
   if 'Wuhan' in cities:compare('Wuhan_pickup_audit')
   if 'Zhuzhou' in cities:run('check_hetang')
   if 'Nanchang' in cities:run('check_jinxian')
  for city in cities:
   if 'municipal' in groups:
    run('check_directory',city)
    run('check_shift',city)
    run('check_dates',city)
    run('check_market',city)
    run('check_first',city)
    run('district_profiles',city)
    run('check_districts',city)
    run('check_rural_first',city)
    run('check_depth',city)
    run('depth_summary',city)
    compare(city+'_depth_summary')
    run('coordination',city)
    run('check_coordination',city)
    for tag in ['cases','summary']:compare(city+'_contact_'+tag)
    run('paired_review',city)
    compare(city+'_paired_review')
    run('absolute_floor',city)
    run('check_absolute',city)
    for tag in ['levels','summary','ranges','checks']:compare(city+'_absolute_'+tag)
    run('union_ceiling',city)
    run('check_union',city)
    for tag in ['cases','districts','summary','verified']:compare(city+'_union_'+tag)
    run('check_return',city)
    run('floor_gaps',city)
    run('check_floor_gaps',city)
    for tag in ['gaps','witnesses','verified']:compare(city+'_floor_'+tag)
    compare(city+'_rural_first_summary')
    compare(city+'_first_differences')
    run('district_summary',city)
    for tag in ['_internal_summary','_internal_balance','_internal_reach']:compare(city+tag)
    if city=='Wuhan':
     run('check_zone','rural')
     for area in ['zone7','zoneouter','zonedraw']:
      run('check_zone',area)
      run('check_policy_reply',city,'--spec',area)
      compare('Wuhan_'+area+'_refusal_summary')
      if area!='zonedraw':
       run('zone_fixed',area,'--check')
       compare('Wuhan_'+area+'_fixed_summary')
    variants=[] if city=='Wuhan' else ['districtweights','districtunion'] if city=='Nanchang' else ['densitymatch']
    for variant in variants:
     run('check_census_profiles',city,variant)
     run('check_policy_reply',city,'--spec',variant)
     compare(city+'_'+variant+'_refusal_summary')
    run('check_portable',city,*SCENARIOS)
    run('check_transfer',city)
    run('check_quota',city)
    run('check_inclusion',city)
    run('policy_followup',city)
    run('check_policy_reply',city)
    compare(city+'_policy_changes')
    compare(city+'_policy_summary')
    run('check_burden',city)
    compare(city+'_burden_summary')
    run('check_headcounts',city)
    run('headcounts',city)
    compare(city+'_double_summary')
    run('check_connector',city)
    compare(city+'_connector_summary')
    run('check_scale',city)
    compare(city+'_scale_summary')
   if 'ceilings' in groups:
    other=['districtweights','districtunion'] if city=='Nanchang' else ['zone7','zoneouter','zonedraw'] if city=='Wuhan' else []
    run('certify_limits',city,'rural','walk','rural960',*other)
  if 'municipal' in groups or 'changsha' in groups:
   if 'municipal' in groups:
    run('synthesis',*cities)
    run('screened_access',*cities)
    compare('municipal_retention')
    for c in cities:compare(c+'_screened_access')
    for file in 'sample agreements presence differences floors scenarios geographies'.split():compare('municipal_'+file)
   else:
    sys.path.insert(0,str(tmp/'code'))
    from synthesis import calibrations
    calibrations()
   for file in ['calibrated_goals','calibrated_changes','calibrated_screening']:compare(file)
 print('All requested checks passed.',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('group',nargs='*',help='operations, institutions, changsha, municipal, notice, ceilings, or all. No argument checks file hashes only.')
 p.add_argument('--cities',choices=ALL,nargs='+')
 a=p.parse_args()
 if not __debug__:raise RuntimeError('Do not use -O. The verification uses assertions.')
 assert set(a.group)<={'operations','changsha','municipal','notice','institutions','ceilings','all'}
 good(W)
 if a.group:replay(a.group,ALL if not a.cities else [c for c in ALL if c in a.cities])
