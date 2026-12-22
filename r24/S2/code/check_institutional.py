"""Read only facility tables. Check every eight-place list with Python's standard library."""
import csv,itertools,math,sys
from pathlib import Path
def run(root=None):
 root=Path(root) if root else Path(__file__).resolve().parents[1]
 def rows(stem,base='data'):
  with (root/base/(stem+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
 def table(stem):return {r['site']:r for r in rows(stem)}
 def output(stem):return rows('institution_'+stem,'results')
 def ids(string):return frozenset(string.split())
 history=table('county_previous')
 awards=table('county_annual')
 scored={(r['site'],r['quarter']):r['score'] for r in rows('county_assessments') if r['score']}
 facility_lines=rows('county_totals')
 raw={(r['site'],r['quarter']):int(r['reported_orders']) for r in facility_lines}
 cohort=[r for r in rows('county_sites') if r['listed_april']=='True']
 area={r['site']:r['area'] for r in cohort}
 sites=set(area)
 assert len(sites)==len(cohort)==14 and len(set(area.values()))==5
 assert set(s for s in history if history[s]['april']=='True')==sites
 assert sum(1 for s in history if history[s]['prior']=='True')==18
 assert set(s for s in history if history[s]['change_quarter'])=={'NC06'} and history['NC06']['change_quarter']=='2'
 assert {s for s in sites if history[s]['class_label']=='False'}=={'NC03'}
 assert {s for s in sites if history[s]['prior']=='False'}=={'NC14'}
 # Counts read separately from the two published facility sheets, in April roster order.
 future={s:raw.get((s,'2026Q3'),0) for s in area}
 prior={s:raw.get((s,'2026Q1'),0) for s in area}
 assert list(future.values())==[12664,132,0,0,14,287,0,299,390,166,343,488,2,609]
 assert list(prior.values())==[7152,57,125,19,6057,197,0,1,377,47,308,349,431,0]
 assert sum(future.values())==15394
 assert (sum(v for (s,q),v in raw.items() if q=='2026Q1')-15402)==1
 proposed={s:int(awards[s]['proposed_CNY'] or 0) for s in area}
 assert {s:v for s,v in proposed.items() if v}=={'NC01':10000,'NC06':20000,'NC10':10000,'NC11':10000}
 july={s for s in sites if (s,'2026Q2') in scored}
 sept={s for s in sites if (s,'2026Q3') in scored}
 seen={s for s in sites if future[s]>0}
 assert july==sites-{'NC03','NC04','NC07','NC13'} and sept==july-{'NC05'}
 assert (seen-sept)=={'NC05','NC13'} and (seen&sept)==sept
 assert {s for s in sept if area[s]=='Liantang'}=={'NC06','NC14'}
 def value(pack):return sum(future[s] for s in pack)
 def regions(pack):return len({area[s] for s in pack})
 def prize(pack):return sum(proposed[s] for s in pack)
 first={s for s in sites if history[s]['prior']=='True'}
 full={s for s in sites if history[s]['prior_scores']=='4'}
 assert len(first)==13 and len(full)==10
 inputs=output('panel')
 for a in inputs:
  s=a['site']
  assert a['area']==area[s] and int(a['previous'])==prior[s] and int(a['later'])==future[s]
  assert (a['prior']=='True')==(s in first) and (a['complete']=='True')==(s in full)
  assert (a['status']=='True')==(s=='NC06') and (a['score_2']!='')==(s in july) and (a['score_3']!='')==(s in sept)
  assert int(a['proposal'])==proposed[s] and a['score_year']==awards[s]['average']
  for col,attr in [('label','strict'),('legal','broad'),('similar','similar')]:assert a[col]==(history[s][attr] or 'False')
 # Ties involve only the two zero scores. Vary their supplied order in both directions.
 lists=output('orders')
 assert len(lists)==8
 for a in lists:
  scores=dict(prior)
  assert a['signal']=='Published'
  key=lambda s:(-scores[s],int(s[2:])*(1 if a['reverse']=='False' else -1))
  order=sorted(area,key=key)
  leaders={b:min([s for s in area if area[s]==b],key=key) for b in set(area.values())}
  group=sorted(order,key=lambda s:(key(leaders[area[s]]),key(s)))
  nomination=sorted(order,key=lambda s:(s!=leaders[area[s]],key(s)))
  ranking={'G':group,'D':order,'N':nomination,'All':list(area)}[a['rule']]
  m=8 if a['rule']!='All' else 14
  q=frozenset(ranking[:m])
  assert ids(a['members'])==q and int(a['n'])==m
  assert [int(a[t]) for t in ['listed','areas','scored','volume','currency','proposals']]==[len(q&seen),regions(q&seen),regions(q&sept&seen),value(q),prize(q),sum(proposed[s]>0 for s in q)]
  if a['rule']=='N':assert {area[s] for s in q&seen}-{area[s] for s in q&seen&sept}=={'Liantang'}
 # Use only the first-quarter facility totals. Deduct the one-visit discrepancy in turn
 # from each reported line, without assuming which is responsible.
 baseline={r['rule']:ids(r['members']) for r in lists if r['signal']=='Published' and r['reverse']=='False'}
 declared=[s for (s,q),v in raw.items() if q=='2026Q1' and v>0]
 assert len(declared)==15
 for amend in declared:
  for sign in [1,-1]:
   ranked=sorted(area,key=lambda s:(-prior[s]+int(s==amend),sign*int(s[2:])))
   place=list(dict.fromkeys(area[s] for s in ranked))
   top=[next(s for s in ranked if area[s]==a) for a in place]
   assert set(ranked[:8])==baseline['D']
   assert set([s for a in place for s in ranked if area[s]==a][:8])==baseline['G']
   assert set((top+[s for s in ranked if s not in top])[:8])==baseline['N']
 cases=output('screens');assert len(cases)==88
 assert len({(r['scope'],r['outcome'],r['match'],r['screen']) for r in cases})==88
 poolsets={scope:[frozenset(x) for x in itertools.combinations(sorted(pool),8)] for scope,pool in [('April',sites),('July',july)]}
 allowed={'All':sites,'Past':first,'No explicit change':sites-{'NC06'},'Past except change':first-{'NC06'},'Four scores':full}
 for mode in ['strict','broad','similar']:
  allowed[mode]={s for s in area if history[s][mode]=='True'}
  allowed['Four '+mode]=allowed[mode]&full
 assert allowed['strict']<allowed['broad']<allowed['similar']
 tested=0
 for r in cases:
  pool=sites if r['scope']=='April' else july
  name=r['screen']
  keep=allowed[name]&pool
  if r['match']=='Literal' and name not in ['All','No explicit change']:keep=keep-{'NC03'}
  assert ids(r['eligible'])==keep and int(r['allowed'])==len(keep)
  positive=seen if r['outcome']=='Positive' else seen&sept
  sets=poolsets[r['scope']]
  assert len(sets)==int(r['subsets'])==math.comb(len(pool),8)
  best=max(map(value,sets))
  assert best==15246==int(r['full_best']) and int(r['min_total'])==math.ceil(best*.9)==13722
  assert int(r['usable_areas'])==regions(positive&keep) and int(r['at_most_eight'])==sum(sorted([future[s] for s in keep],reverse=True)[:8])
  assert int(r['currency'])==prize(keep) and int(r['proposals'])==sum(proposed[s]>0 for s in keep)
  union=[t for t in sets if regions(positive&t)==5]
  highest=max([value(t) for t in union if t<=keep],default=None)
  assert highest==(int(r['combined']) if r['combined'] else None)
  meets=[t for t in union if 10*value(t)>=9*best]
  assert len(meets)==int(r['unrestricted']) and sum(t<=keep for t in meets)==int(r['achievable'])
  gap=min(len(t-keep) for t in meets)
  plans=[t-keep for t in meets if len(t-keep)==gap]
  assert (gap,len(plans),frozenset.intersection(*plans))==(int(r['minimum']),int(r['plans']),ids(r['required']))
  tested+=len(sets)
 print('Institution-only checks passed for',len(lists),'ranking cases,',len(cases),'tests and',tested,'list comparisons')
if __name__=='__main__':run(*sys.argv[1:])

"""Independent checks of all institution-only inputs to the manuscript and artwork."""
import csv, itertools, math, sys
from pathlib import Path
def external(root=None):
 root=Path(root) if root else Path(__file__).resolve().parents[1]
 def rows(k,sub='results'):
  with (root/sub/(k+'.csv')).open() as f:return list(csv.DictReader(f))
 def d(k):return rows(k,'data')
 ro=rows('institution_orders')
 assert {x['signal'] for x in ro}=={'Published'}
 assert [(int(x['volume']),int(x['areas'])) for x in ro if x['reverse']=='False']==[(13587,2),(14188,3),(14366,5),(15394,5)]
 panel={x['site']:x for x in rows('institution_panel')}
 assert max(panel,key=lambda i:float(panel[i]['score_year'] or 0))=='NC06'
 assert float(panel['NC06']['score_year'])==93.5 and int(panel['NC06']['proposal'])==20000
 sets=[set(x) for x in itertools.combinations(panel,8)]
 volume=lambda x:sum(int(panel[i]['later']) for i in x)
 best=max(map(volume,sets))
 ok=[x for x in sets if 10*volume(x)>=9*best and len({panel[i]['area'] for i in x if panel[i]['score_3'] and int(panel[i]['later'])})==5]
 assert len(sets)==3003 and len(ok)==231
 missing=[sum(panel[i]['complete']=='False' for i in x) for x in ok]
 assert missing.count(0)==0 and missing.count(1)==60
 score={a['site'] for a in d('county_assessments') if a['quarter']=='2026Q2' and 'not operating' in a['state']}
 lost={a['location'] for a in d('linked_locations') if a['record'] in score}
 a=next(x for x in rows('linked_walks') if x['scope']=='July out')
 assert set(a['codes'].split())==lost and len(lost)==len(score)==4
 assert round(float(a['only'])/float(a['before'])*100,2)==27.88
 for m,base,remaining in [('N',183,172),('O',186,173)]:
  q=[x for x in rows('linked_losses') if x['menu']==m and x['standard']=='rural_half' and x['scope']=='July out']
  assert len(q)==200 and sum(x['initial']=='True' for x in q)==base and sum(x['retained']=='True' for x in q)==remaining
  assert all(set(x['affected'].split())<=lost for x in q)
 for a,b,v in [('2025Q4','2026Q2',[2,4,6]),('2026Q1','2026Q3',[2,3,4])]:
  x={j['strict_key']:j['township'] for j in d('rural_units') if j['quarter']==a}
  y={j['strict_key']:j['township'] for j in d('rural_units') if j['quarter']==b}
  assert len(x)==29
  for m,n in zip('GDN',v):
   opts=[q for q in rows('township_ties') if q['key']=='strict_key' and q['earlier']==a and q['rule']==m]
   assert opts
   for q in opts:
    s=set(q['selected'].split())
    assert len(s)==16 and s<=x.keys() and len({y[i] for i in s&y.keys()})==n==int(q['towns'])
 wh={a['id']:a for a in rows('wuhan_attendance')}
 vol=lambda j:int(wh[j]['approved_visits'])
 assert len(wh)==16 and sum(map(vol,wh))==45614 and sum(vol(j)>0 for j in wh)==12
 assert all(int(a['visits'])==vol(a['record']) for a in d('WEDZ_proposals'))
 choices=list(itertools.combinations(wh,9))
 total=lambda s:sum(map(vol,s))
 limit=max(map(total,choices))
 match=[set(s) for s in choices if 10*total(s)>=9*limit and len({wh[j]['street'] for j in s if vol(j)})==5]
 assert len(choices)==11440 and limit==44773 and len(match)==79
 common=set.intersection(*match)
 assert len(common)==4 and {'WH04','WH09'}<=common and vol('WH09')==8304
 for a in rows('published_losses'):
  if a['percent']=='90':assert (a['required']=='True')==(a['record'] in common)
 paired={a['code']:(round(float(a['walk'])),int(a['volume'])) for a in rows('evidence_population')}
 assert paired=={'WH04':(67,9326),'WH07':(166,3551),'WH10':(79,1712),'WH13':(565,7942),'WH15':(243,6163)}
 if (root/'results/Wuhan_market_population.csv').exists():
  population={q['location']:float(q['walk']) for q in rows('Wuhan_market_population')}
  for a in d('linked_locations'):
   if a['city']=='Wuhan':
    assert paired[a['record']][0]==round(population[a['location']])
 assert max(wh,key=vol)==min(paired,key=lambda k:paired[k][0])=='WH04'
 assert {r['record'] for r in d('linked_locations') if r['city']=='Wuhan'}==set(paired)
 assert all(p[1]==vol(k) and p[0]<800 for k,p in paired.items())
 print('County, township, linkage and Wuhan checks passed. Independent enumeration:',len(sets),len(choices))
if __name__=='__main__':external(*sys.argv[1:])
