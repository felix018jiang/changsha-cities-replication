"""Check the five in-scope 2025 awards, public reports and district-restricted labels.
Use on a working copy only, with the original municipal site files and archived public pages.
"""
from pathlib import Path
import hashlib,html,json,re,sys
import pandas as pd
base=Path(__file__).resolve().parents[1]
data=base/'data'
inputs=Path(sys.argv[1]) if len(sys.argv)>1 else base.parent
receipts={r['file']:r for r in map(json.loads,(inputs/'sources/receipts.jsonl').read_text().splitlines())}
checked=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def clean(t):return re.sub(r'\s+','',html.unescape(re.sub('<[^>]*>',' ',t)))
def source(key,date,*terms):
 r=receipts[key+'.html']
 path=inputs/'sources'/r['file']
 assert sha(path)==r['sha256']
 s=path.read_text(encoding='utf-8')
 text=clean(s)
 for term in (date,)+terms:assert term in text,(key,term)
 checked.append((key,date,r['url'],r['accessed'],r['sha256']))
 return s
source('hn_entry25','2025-08-29','2025年9月1日至10日','申报+推荐','申请表')
source('hn_review25','2025-11-13','报名参与评选的300余家','最终有20家')
raw=source('hn_award25','2025-10-09','10家为','现予公示')
lines=[clean(x) for x in re.findall(r'(?is)<p\b[^>]*>(.*?)</p\s*>',raw) if clean(x)]
winners=[]
for mark in ['最受欢迎','十佳口碑']:
 start=next(i for i,s in enumerate(lines) if s.startswith('“湖南省'+mark) and s.endswith('获选名单'))
 winners.extend(lines[start+1:start+11])
assert len(set(winners))==len(winners)==20
# All 20 were inspected. Preserve the jurisdiction in print, including cities subordinate
# to a prefecture, so the exclusions can be audited against the two lists.
areas='长沙市 湘潭市 衡南县 绥宁县 汨罗市 益阳市 郴州市 永州市 通道县 娄底市 长沙市 浏阳市 攸县 衡山县 岳阳县 常德市 张家界市 益阳市 蓝山县 永顺县'.split()
inside={'长沙市':'Changsha','浏阳市':'Changsha','湘潭市':'Xiangtan','攸县':'Zhuzhou'}
for area,place in zip(areas,winners):assert place.startswith(area)
keep={i+1:inside[a] for i,a in enumerate(areas) if a in inside}
assert keep=={1:'Changsha',2:'Xiangtan',11:'Changsha',12:'Changsha',13:'Zhuzhou'}
source('hn_qiao_meal','2025-10-24','乔口社区的三湘怡养老年助餐服务点','接了社区助餐点','送餐上门','商户')
source('hn_xianfangyuan','2025-11-05','下摄司街道半边街社区贤芳苑老年食堂','报名参加活动评选后')
source('hn_yangtianhu','2025-04-27','仰天湖社区老年餐厅','2024年5月','劳动西路339号','日均接待300人次','日均接待量突破400人次')
source('hn_tang_gaofeng','2026-06-30','荷花街道唐洲社区高峰居家养老服务站的就餐区','坐满了前来用餐的老人')
source('hn_yining','2024-09-25','攸县城区党校路的颐宁园中央大厨房','攸县颐宁园老年公寓承接运营','为四个街道提供送餐服务')
inputs_used=[];frames={}
for c in dict.fromkeys(keep.values()):
 for kind in ['all','sites']:
  path=inputs/'data'/f'{c}_{kind}.csv'
  v=pd.read_csv(path)
  frames[c,kind]=v
  inputs_used.append([c,kind,len(v),sha(path)])
proposals=[
 (1,'Qiaokou',430112,'乔口社区','乔口镇','三湘怡养','hn_qiao_meal','Distinctive name and community'),
 (2,'Banbianjie',430304,'半边街社区','下摄司街道','贤芳苑','hn_xianfangyuan','Community only'),
 (11,'Yangtianhu',430103,'仰天湖社区','裕南街街道','仰天湖','hn_yangtianhu','Community and month, address differs'),
 (12,'Tangzhou',430181,'唐洲社区','荷花街道','唐洲社区老年助餐点','hn_tang_gaofeng','Two locations for one community name'),
 (13,'Yiningyuan',430223,'颐宁园','联星街道','党校路19号','hn_yining','Name and door number on award list')]
links=[]
for pos,label,district,token,sub,term,doc,basis in proposals:
 c=keep[pos]
 assert all(a in winners[pos-1] for a in [token,term,sub])
 def lookup(frame):
  return frame[(frame.reported==district)&frame.name.str.contains(token,regex=False,na=False)]
 original=lookup(frames[c,'all'])
 mapped=lookup(frames[c,'sites'])
 assert set(original.id)==set(mapped.id) and len(mapped)==(2 if pos in (12,13) else 1)
 assert mapped.members.eq(1).all() and original.valid.all()
 for i,g in mapped.iterrows():
  street=sub in g.area_name
  short=label
  note=basis
  role='Main'
  if pos==1:assert street and term in g['name']
  if pos==2:
   assert street and term not in g['name'] and term not in g.address
   role='Community'
  if pos==11:
   assert street and g.registered_date_field.startswith('2024-05') and '石子冲' in g.address and '劳动西路' not in g.address
   role='Community'
  if pos==12:
   assert street
   if '高峰' in g['name']:
    assert term not in g['name'] and '高峰' in g.address
    short+=' / Gaofeng';note='Report names Gaofeng, award omits branch';role='Alternative'
   else:
    assert term in g['name'] and '安置区' in g.address
    role='Community'
  if pos==13:
   if street:
    assert term in g.address
    short+=' / Dangxiao Road'
   else:
    assert '新市镇' in g.area_name and term not in g.address
    short+=' / Xinshi';note='Different town, excluded';role='Excluded'
  links.append([pos,c,short,i,doc,role,note,int(street),int(term in g['name']),int(term in g.address)])
def save(rows,names,key):
 pd.DataFrame(rows,columns=names.split()).to_csv(data/(key+'.csv'),index=False)
save([(i+1,a,inside.get(a,'')) for i,a in enumerate(areas)],'row area municipality','hunan_jurisdictions')
save(checked,'source date url accessed sha256','hunan_sources')
save(inputs_used,'city table rows sha256','hunan_inputs')
save(links,'entry city label site account role interpretation street string_in_name string_in_address','hunan_links')
print('20 award entries, five in scope. Seven possible links tracked including branches.')
