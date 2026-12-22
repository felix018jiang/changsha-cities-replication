"""Year-safe notice rows for the community crosswalk."""
from evidence import v,tag,fmt
def notice_rows():
 rows=[]
 for j,q in enumerate(v('notice_overlap').itertuples()):
  year=str(int(q.year))
  key='notice'+str(j)
  assert year==fmt(key+'year','y')
  rows.append([q.community,{'WEDZ':'Development zone','Jiangxia':'Jiangxia'}[q.group],tag(key+'year','y'),tag(key+'lines'),tag(key+'register')])
 return rows
