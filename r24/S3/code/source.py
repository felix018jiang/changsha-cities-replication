"""Extract the named localities. Run only with the dated public sources, not with order files."""
from pathlib import Path
import hashlib,html,json,re,sys
import pandas as pd
HERE=Path(__file__).resolve().parents[1]
root=HERE.parent if len(sys.argv)==1 else Path(sys.argv[1])
output=HERE/'data'
sources={r['file']:r for r in map(json.loads,(root/'sources/receipts.jsonl').read_text().splitlines())}
checked=[]
def clean(x):return re.sub(r'\s+','',str(x))
def document(key):
 r=sources[key+'.html']
 s=root/'sources'/r['file']
 assert hashlib.sha256(s.read_bytes()).hexdigest()==r['sha256']
 checked.append([key,r['url'],r['accessed'],r['sha256']])
 return clean(html.unescape(re.sub('<[^>]*>',' ',s.read_text())))
def parse():
 a,b=document('cir_cs_red'),document('cir_cs_record')
 w=document('wedz_pilots22')
 assert '2023' in a and '2023' in b and '2022-06-07' in w
 assert '王家陇社区' in a and '王家垅社区' in b
 names=[]
 for q in re.finditer(r'(开福区|雨花区|天心区|芙蓉区|湘江新区|望城区|宁乡市|长沙县|浏阳市)[：:]([\u4e00-\u9fff]{2,8}社区)、([\u4e00-\u9fff]{2,8}社区)',a):
  assert q.group(0).replace('王家陇','王家垅') in b
  for nm in q.group(2,3):names.append(['Changsha',q[1],nm])
 assert len(names)==18,len(names)
 body=w.split('12个区的37个社区纳入试点范围，分别是')[1].split('。')[0]
 for block in body.split('；'):
  group,part=block.split('的',1)
  for nm in part.split('、'):names.append(['Wuhan',group,nm])
 assert len(names)==55 and all(k[-1].endswith('社区') for k in names)
 assert len({(x[0],x[1]) for x in names})==21
 return names
aliases={'湘江新区':['岳麓区','高新区'],'武汉经开区':['汉南区（武汉开发区）'],'东湖高新区':['东湖新技术开发区'],'东湖风景区':['东湖生态旅游风景区'],'青山区':['青山区（武汉化工区）']}
variants={'王家陇社区':['王家垅社区','王家垄社区'],'金龙花园及百灵社区':['金龙花园社区','百灵社区']}
def jiangxia():
 # Keep the blank volume on line 4 distinct from zero. The table has two header rows.
 document('cir_jx2023')
 raw=(root/'sources/cir_jx2023.html').read_text()
 group=re.findall('<tr[^>]*>(.*?)</tr>',raw,re.I|re.S)
 cells=lambda g:[clean(html.unescape(re.sub('<[^>]*>',' ',a))) for a in re.findall('<td[^>]*>(.*?)</td>',g,re.I|re.S)]
 matrix=[cells(t) for t in group]
 items=[('龙井','Longjing'),('河头','Hetou'),('金龙','Jinlong'),('十字岭','Shiziling'),('金港一号','Jingang Yihao')]
 complete=matrix[2:7]
 assert len(complete)==5 and '2023' in raw and '18281' in matrix[7]
 d=pd.read_csv(root/'data/Wuhan_all.csv',dtype=str).fillna('')
 d=d[d.area_name.str.split('/').str[2]=='江夏区']
 out=[]
 for i,(entry,(nm,roman)) in enumerate(zip(complete,items),1):
  assert nm+'社区' in entry[-5] and entry[-3] in ('','110','113','815','17243')
  mask=d.name.str.contains(nm+'社区');alt=d.address.str.contains(nm+'社区')
  out.append(dict(line=i,community=roman,visits=entry[-3],grant_10000_CNY=entry[-2],pilot='W36' if nm=='河头' else '',
    by_name=int(mask.sum()),by_address=int(alt.sum()),either=int((mask|alt).sum())))
 assert sum(int(e['visits'] or '0') for e in out)==18281
 pd.DataFrame(out).to_csv(output/'jiangxia.csv',index=False)
def compile_all():
 names=parse()
 jiangxia()
 data=[];links=[];checks=[]
 for c,expected,retained in [('Changsha',1156,1084),('Wuhan',679,548)]:
  raw=pd.read_csv(root/('data/'+c+'_all.csv'),dtype=str).fillna('')
  sites=pd.read_csv(root/('data/'+c+'_sites.csv'),dtype=str).fillna('')
  keys={k:i for i,v in enumerate(sites.member_ids) for k in v.split()}
  assert len(raw)==expected and len(sites)==retained and raw.id.is_unique
  assert len(keys)==sum(int(x) for x in sites.members) and set(keys)==set(raw.loc[raw.status=='Location retained','id'])
  for kind,frame in [('all',raw),('sites',sites)]:
   path=root/('data/'+c+'_'+kind+'.csv')
   checks.append([c,kind,len(frame),hashlib.sha256(path.read_bytes()).hexdigest()])
  for j,(city,area,term) in enumerate([p for p in names if p[0]==c],1):
   expected_areas=aliases.get(area,[area])
   tag=c[0]+str(j).zfill(2)
   alternatives=variants.get(term,[])
   data.append([city,tag,area,term,'|'.join(expected_areas),'|'.join(alternatives)])
   for k,row in enumerate(raw.itertuples()):
    region=row.area_name.split('/')[2]
    count=lambda t:(t in clean(row.name),t in clean(row.address))
    s,v=count(term)
    extra=any(any(count(t)) for t in alternatives)
    if not (s or v or extra):continue
    links.append([tag,k,keys.get(row.id,-1),region,int(region in expected_areas),int(s),int(v),int(extra)])
 for name,cols,items in [('places','city code group community directory_groups alternative',data),
      ('matches','code record site directory_group group_ok name address alias',links),
      ('public_sources','source url accessed sha256',checked),('input_hashes','city table rows sha256',checks)]:
  df=pd.DataFrame(items,columns=cols.split());df.to_csv(output/(name+'.csv'),index=False)
 if __name__=='__main__':
  print(len(data),'designations',len(links),'record links')
  for tag,k,site,region,ok,s,v,u in links:
   if not ok or site==-1:print(tag,site,region,ok,s,v,u)
if __name__=='__main__':compile_all()
