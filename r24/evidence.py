"""R24 evidence register. All quantitative displays call this module with semantic keys."""
from paths import *
import pandas as pd,numpy as np, re, math,json,hashlib,csv
from functools import lru_cache
F={};FILES={}
@lru_cache(None)
def load(base,name):
 p=base/(name+'.csv')
 FILES[p]=hashlib.sha256(p.read_bytes()).hexdigest()
 return pd.read_csv(p,low_memory=False,float_precision='round_trip')
def r(n):return load(R,n)
def u(n):return load(U,n)
def v(n):return load(V,n)
def ins(n):return load(I/'results',n)
def unique(df):
 assert len(df)==1,len(df)
 return df.iloc[0]
def put(source,**items):
 for k,x in items.items():
  assert k not in F and np.isfinite(x),(k,x)
  F[k]=(float(x),source)
def fmt(key,style=''):
 x=F[key][0]
 if style=='word':
  assert int(x)==x
  return 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()[int(x)]
 if style=='y':return str(int(x))
 return format(x,',.'+(style or '0')+'f')
def tag(key,style=''):return '{'+key+(':'+style if style else '')+'}'
def expand(t):return re.sub(r'\{(\w+)(?::(\w+))?\}',lambda m:fmt(m[1],m[2] or ''),t)
def fields(src,pre,row,cols):
 put(src,**{pre+col:row[col] for col in cols.split()})
cities=['Changsha','Zhuzhou','Xiangtan','Wuhan','Nanchang']
rules=dict(G='grouped',D='addresses',N='nominated',O='open')
pop=r('inventory'); types=['meal','care','day','park'];clear=pop[types].min(axis=1)>0
w=pop.priority.sum();h=pop.loc[clear,'priority'].sum()
put('R/inventory • all origins and circles where all types reach someone',circles=len(pop),districts=pop.district.nunique(),types=len(types),total=pop.population.sum(),depr=w,passcir=clear.sum(),hidden=h,hiddenpct=100*h/w,allmiss=(clear&(pop.all_four<1e-8)).sum())
for name,code in [('dj','C221'),('cl','C103')]:
 a=unique(pop[pop.circle==code])
 put('R/inventory • '+code,**{name+'pct':100*a.priority/a.population,name+'pop':a.population,name+'z':a.priority,name+'meal':a.meal})
a=r('matched_lists'); A,Bb=[unique(a.query('rep==0 and menu==@m')) for m in ['inventory','circles']]
rep=r('repair').query("design=='720'")
e=unique(rep.query("rep==0 and rule=='inventory'"))
p1,p2=[rep.query('rep>0 and rule==@m').set_index('rep') for m in ['inventory','filled']]
paired=(p1.missed_in_plan=='Furong')&(p2.missed_in_plan=='Furong')
l=p1.missed_on_list.eq('none');rr=p2.missed_on_list.eq('none')
put('R/matched_lists + R/repair • rep 0',K=len(A.selected_sites.split()),L=A.reviewed,opts=e.furong_options,baseMax=A.maximum_Z,rankMax=Bb.maximum_Z,difference=Bb.maximum_Z-A.maximum_Z,price=e.cost_positive,rate=A.maximin_pct)
put('R/repair • design 720, rep > 0, inventory vs filled',draws=len(p1),pairs=paired.sum(),left=(paired&l&~rr).sum(),right=(paired&~l&rr).sum(),both=(paired&l&rr).sum(),neither=(paired&~l&~rr).sum(),gain=(p2.maximum_Z>p1.maximum_Z+1e-5).sum(),diff=(p2.maximum_Z-p1.maximum_Z).median(),med=p1.reviewed.median(),minL=p1.reviewed.min(),maxL=p1.reviewed.max())
for m,g in zip('AB',[p1,p2]):
 miss=g.missed_in_plan.ne('none');lock=g.missed_on_list.ne('none')
 assert not (lock&~miss).any()
 put('R/repair • '+g.rule.iloc[0],**{m+'miss':miss.sum(),m+'switch':(miss&~lock).sum(),m+'blocked':lock.sum(),m+'fit':(~miss).sum()})
reg=u('registry_partition');pot=reg.records.sum()
put('U/registry_partition • field_group',places=pot,C=reg[reg.field_group==1].records.sum(),baseline=reg[reg.field_group==0].records.sum(),vintage=unique(reg.query('field_group==1')).year)
loo=u('matched_stability').query("menu=='open' and promise=='two'")
strata=load(R.parent/'data','strata')
fur=set(strata.query("stratum=='Furong'").column)
ids=[set(map(int,x.split())) for x in loo.list_code]
universe=set.union(*ids);assert universe==set(strata.column)==set(u('Circles_market_population').location)
assert len({len(x&fur) for x in ids})==len({len((universe-x)&fur) for x in ids})==1
put('U/matched_stability open.list_code + U/Circles_market_population.location • R22 data/strata label join, all draws',furBase=len((universe-ids[0])&fur),furCand=len(ids[0]&fur))
x=r('extensions')
for lab,s,j in [('s','matched','720'),('p','pooled_matched','pooled'),('m','all_meal','')]:
 b=x.query('series==@s and rep>0')
 if j:
  q=r('equity_'+j).query('rep>0')
  for m,f in [('inventory','Inv'),('circles','Rank'),('addresses','Ind'),('nominated','Nom')]:
   put('R/equity_'+j+' • '+m+' maximin_pct > 0',**{lab+f:(q.loc[q.rule==m,'maximin_pct']>1e-7).sum()})
 for k,name in rules.items():
  g=b[b.menu==name].set_index('rep')
  pos=g.required_rate>1.e-7; conflict=g.higher_B_total_lower_floor;ok=g.state.eq('joint')
  z=unique(u(s+'_stability_summary').query("menu==@name and promise=='two' and positive"))
  assert z.trials==pos.sum() and z.feasible==(pos&ok).sum()
  put('R/extensions • '+s+' / '+name,**{lab+k+'all':ok.sum(),lab+k+'yes':(pos&ok).sum(),lab+k+'split':(conflict&ok).sum()})
  put('U/'+s+'_stability_summary • positive two '+name,**{lab+k+'safe':z.robust})
 put('R/extensions • '+s+' paired_reviews, required_rate, higher_B_total_lower_floor',**{lab+'med':g.paired_reviews.median(),lab+'n':len(g),lab+'pos':pos.sum(),lab+'conf':conflict.sum()})
j=r('joint_benchmarks').query("series=='filled' and higher_B_total_lower_floor")
assert len(j)==F['sconf'][0]
put('R/joint_benchmarks • filled conflicts, paired',dOnly=(j.addresses_joint&~j.grouped_joint).sum(),gOnly=(~j.addresses_joint&j.grouped_joint).sum())
a=unique(u('group_geography').query("mode=='shared'"))
put('U/group_geography • shared',multi=a.multiple,eligible=a.places-a.no_unit)
mem=u('membership_cases').query("standard=='original' and conflict").pivot(index='rep',columns='menu',values='two')
put('U/membership_cases • original conflict',old=mem.shared.sum(),fixed=mem.prior.sum(),rescored=mem.lead.sum(),wins=(mem.lead&~mem.shared).sum(),loss=(mem.shared&~mem.lead).sum())
for i,(k,g) in enumerate(u('proxy_hosts').groupby('proxies')):
 row=g.set_index('rule')
 put('U/proxy_hosts • proxies='+str(k),**{'st'+str(i)+t:v for t,v in dict(proxy=k,count=row.pool.iloc[0],review=row.at['addresses','n'],removed=row.removed.iloc[0],**{m:row.at[s,'possible'] for m,s in rules.items()}).items()})
t=u('proxy_host_repair').query("method=='replace last' and possible")
assert len(t) and t.minimum_group.eq('Yuelu').all()
put('U/proxy_host_repair • successful replace last',exchange=1)
withdraw=u('withdrawal_cases').query("promise=='two' and positive").set_index(['rep','menu'])
a,b=[withdraw.xs(k,level='menu') for k in ['nominated','open']]
frag=a.feasible&~a.robust;fix=frag&b.robust
t=u('nominated_minimum_checked').query("promise=='two'").set_index('rep').loc[fix[fix].index]
assert t.exact.all() and (t.changes==t.bound).all()
put('U/withdrawal_cases + U/nominated_minimum_checked • successful fragile nomination lists with open recourse',frag=frag.sum(),unchange=(frag&~b.robust).sum(),edits=fix.sum(),edmed=t.changes.median(),edhi=t.changes.max(),edlo=t.changes.min(),revised=a.robust.sum()+fix.sum())
for k in ('two','rural'):
 q=unique(u('Circles_contact_summary').query('goal==@k and menu=="G"'))
 fields('U/Circles_contact_summary • '+k,k,q,'n individual alternative more_sites save_places')
q=unique(u('Circles_internal_summary').query("menu=='O'"))
fields('U/Circles_internal_summary • O','ru',q,'two none three one all_positive extremes each smallest metres')
for m in ['Walk','Direct']:
 q=unique(u('spread_rule_summary').query('score==@m and k==1'))
 fields('U/spread_rule_summary • '+m+' k=1',m,q,'all_six three')
sample=u('municipal_sample').set_index('city')
put('U/municipal_sample • distinct municipalities',cities=len(sample))
for city in cities:
 z=sample.loc[city]
 fields('U/municipal_sample • '+city,city,z,'districts locations candidates reviews openings positive')
 put('U/municipal_sample • median_positive_rate x 10 per thousand, '+city,**{city+'local':10*z.median_positive_rate})
 for k in 'GDNO':
  row=unique(u('municipal_agreements').query('city==@city and menu==@k and promise=="rural"'))
  fields('U/municipal_agreements • rural '+city+' '+k,city+k,row,'initial robust')
 g=u(city+'_floor_gaps').query('menu=="N" and level==2').iloc[0]
 fields('U/'+city+'_floor_gaps • N 2 per thousand',city,g,'passes can_relist open_fails open_passes')
put('U/municipal_agreements • rural G,D combined, O refusal',anyGD=u('municipal_agreements').query('promise=="rural" and menu in ["G","D"]').initial.sum(),anyRob=u('municipal_agreements').query('promise=="rural" and menu=="O"').robust.sum())
sole=v('sole_sites').query('alone>0');d=sole.direct_any==0;n=sole.network_any==0
put('V/sole_sites • alone>0, direct_any vs network_any',sole=len(sole),omitted=d.sum(),rescued=(d&~n).sum(),lost=(~d&n).sum(),still=(d&n).sum(),net=n.sum())
den=v('sole_denominators')
for k in ['urban','town','rural']:
 for s in ['direct','network']:
  row=unique(den.query('scope=="All" and score==@s and group==@k'))
  fields('V/sole_denominators • All '+k+' '+s,k+s[0],row,'older one omitted one_pct no_option_pct all_pct sole_pct')
  sums=v('sole_counts').query('test==@s')[k].sum()
  assert abs(row.omitted-sums)<1.e-4 and abs(100*row.omitted/row.one-row.sole_pct)<1e-7 and abs(100*row.omitted/row.older-row.all_pct)<1e-7
for name,label in [('rural','air'),('ruralroadscore','walk')]:
 q=v('hunan_cases').query('label=="Qiaokou" and variant==@name')
 assert q.rep.is_unique and q.town.eq(q.alone).all()
 put('V/hunan_cases • Qiaokou '+name,**{label+'Q'+k:n for k,n in dict(n=len(q),sole=q.alone.iloc[0],rank=q.home_rank.median(),quota=q.quota.iloc[0],G=q.G.sum(),D=q.D.sum(),N=q.N.sum()).items()})
q=v('hunan_plans').query('city=="Changsha" and menu=="N" and target=="District"')
put('V/hunan_plans • Changsha N District',qpass=q.original.sum(),qreplace=q.one_exchange.sum())
for c in ['Changsha','Wuhan']:
 fields('V/links • Scoped '+c,c,unique(v('links').query("scheme=='Scoped' and city==@c")),'names located')
 fields('V/'+c+'_counts • Scoped Local N',c,unique(v(c+'_counts').query('scheme=="Scoped" and target=="Local" and menu=="N"')),'changed won lost')
 fields('V/rotation_summary • Local Reallocate '+c,c,unique(v('rotation_summary').query("city==@c and target=='Local' and mode=='Reallocate'")),'min_change max_change')
for j,rec in v('notice_overlap').iterrows():
 fields('V/notice_overlap • '+rec.code,'notice'+str(j),rec,'year lines register')
fields('U/Wuhan_zone7_hannan_summary • O','zone',unique(u('Wuhan_zone7_hannan_summary').query('menu=="O"')),'positive success mandatory')
put('U/Wuhan_zone_relations • subdistricts',zoneN=(u('Wuhan_zone_relations').unit!='WEDZ').sum())
for lim in (100,101):
 fields('U/Wuhan_hannan_connections • standard '+str(lim),'hn'+str(lim),unique(u('Wuhan_hannan_connections').query('rule=="standard" and limit==@lim')),'limit site_link served')
for m in ['Walk','Direct']:
 fields('U/Jinxian_summary • '+m,'jx'+m,unique(u('Jinxian_summary').query('method==@m and added=="2"')),'initial n')
for z in ['Centre','Rural']:
 fields('U/Changsha_market_inventory • walk 800 '+z,'cut'+z,unique(u('Changsha_market_inventory').query('metric=="walk" and threshold==800 and group==@z')),'threshold eligible sites retained')
for z in ['rural','rural960']:
 fields('U/Changsha_policy_coverage • walk '+z,z,unique(u('Changsha_policy_coverage').query('scenario==@z and distance=="walk"')),'rural_pct rural_sole_pct')
fields('U/Changsha_double_summary • O','long',unique(u('Changsha_double_summary').query('menu=="O"')),'initial robust')
for k in ['All','G','D','N']:
 fields('I/institution_orders • Published '+k,'nc'+k,unique(ins('institution_orders').query('signal=="Published" and not reverse and rule==@k')),'n volume areas scored')
for name,k in [('All','no'),('Past','past'),('Four scores','history')]:
 fields('I/institution_screens • April, Also scored, Normalised, '+name,k,unique(ins('institution_screens').query('scope=="April" and outcome=="Also scored" and match=="Normalised" and screen==@name')),'subsets achievable allowed minimum plans full_best min_total usable_areas')
fields('I/institution_panel • NC06','coach',unique(ins('institution_panel').query('site=="NC06"')),'score_year proposal')
q=unique(ins('linked_walks').query('scope=="July out"'))
fields('I/linked_walks • July out','july',q,'named only_of_covered only before')
for m in 'NO':
 fields('I/linked_outcomes • July out, rural_half '+m,'july'+m,unique(ins('linked_outcomes').query('standard=="rural_half" and scope=="July out" and menu==@m')),'initial retained lost')
for i,date in enumerate(['2025Q4','2026Q1']):
 put('I/rural_townships.before + I/township_ties.k • strict '+date,**{'rpool'+str(i):ins('rural_townships').query('key=="strict_key" and earlier==@date').before.sum(),'rslots'+str(i):ins('township_ties').k.min()})
 for m in 'GDN':
  q=unique(ins('township_summary').query('key=="strict_key" and earlier==@date and rule==@m'))
  assert q.min_towns==q.max_towns
  fields('I/township_summary • strict '+date+' '+m,'town'+str(i)+m,q,'min_towns')
a=unique(ins('wuhan_totals').query('stratum=="All"'))
fields('I/wuhan_totals • All','wh',a,'n positive zeros visits')
q=unique(ins('published_sets').query('percent==90'))
fields('I/published_sets • Wuhan 90%','wh',q,'k percent lists events_best geographic_units joint required')
for m in ['WH04','WH09']:
 fields('I/published_losses • 90% '+m,m,unique(ins('published_losses').query('percent==90 and record==@m')),'own max_volume max_area')
ew=ins('evidence_population').sort_values('walk')
assert len(ew)==5 and ew.iloc[0].code=='WH04'
put('I/evidence_population • Wuhan approved',matched=len(ew),low=ew.walk.min(),high=ew.walk.max())
for _,t in ew.iterrows():
 loc=unique(load(I/'data','linked_locations').query('record==@t.code')).location
 geom=unique(u('Wuhan_market_population').query('location==@loc'))
 whrow=unique(ins('wuhan_attendance').query('id==@t.code'))
 assert geom.walk==t.walk and whrow.approved_visits==t.volume
 put('U/Wuhan_market_population + I/wuhan_attendance • '+t.code,**{t.code+'walk':geom.walk,t.code+'volume':whrow.approved_visits})
for city in cities:fields('U/municipal_sample • '+city,city,sample.loc[city],'rural town urban')
put('R/inventory • priority / population',deprivation=100*w/pop.population.sum())
for k in 'GDNO':
 put('U/matched_stability_summary • feasible minus robust '+k,**{'loss'+k:F['s'+k+'yes'][0]-F['s'+k+'safe'][0]})

# Verify like-valued targets against their own denominators.
shares=[]
for city in cities:
 g=u(city+'_rural_siting')
 shares.extend(g.total_required/g.total_at_open_max)
 assert np.allclose(g.rate_required,g.rate_at_open_maximin*.5,rtol=1e-10,atol=1e-10)
assert np.allclose(shares,.9,rtol=1e-11,atol=1e-11)
put('U/*_rural_siting • total_required / total_at_open_max across all five municipalities',municipalPct=round(100*np.median(shares)))
pct=[i for i in range(101) if math.ceil(i*F['nofull_best'][0]/100)==F['nomin_total'][0]]
assert pct==[90]
put('I/institution_screens • April, Also scored, All, ceil(full_best × percent / 100) = min_total',countyPct=pct[0])
assert F['countyPct'][0]==F['whpercent'][0]
if __name__=='__main__':print(len(F),'measures from',len(FILES),'inputs')
