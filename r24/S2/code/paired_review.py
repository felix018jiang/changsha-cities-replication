"""Contrast the same square search with and without the additional buffer."""
from common import *
import sys
def run(city):
 a=read(city+'_depth')
 tests=read(city+'_depth_audit')
 assert len(a)==len(tests) and len(a.merge(tests,on=['city','rep','menu','goal','first'],validate='1:1'))==len(a)
 results=[]
 for (goal,more),f in a.groupby(['goal',a.increase.gt(0)]):
  def compare(key):
   t=f.pivot(index='rep',columns='menu',values=key)
   assert not t.isna().any().any()
   return t
  count=compare('first')
  inc=count.buffer-count.G
  success=compare('at_original')
  left=success.G;right=success.buffer
  assert ((~left)|right|(inc>0)).all() and ((~right)|left|(inc<0)).all()
  assert len(count)==f.rep.nunique()
  at=compare('original_reviews')
  assert at.min().min()==at.max().max()
  results.append(dict(city=city,goal=goal,budget='added' if more else 'original',n=len(count),cap=int(at.iloc[0,0]),
   single=count.G.median(),overlap=count.buffer.median(),delta=inc.median(),
   single_first=(inc>0).sum(),overlap_first=(inc<0).sum(),tie=(inc==0).sum(),
   largest=inc.max(),smallest=inc.min(),both=(left&right).sum(),neither=(~left&~right).sum(),
   single_only=(left&~right).sum(),overlap_only=(~left&right).sum()))
 z=pd.DataFrame(results)
 assert z.n.eq(z.single_first+z.overlap_first+z.tie).all() and z.n.eq(z.both+z.neither+z.single_only+z.overlap_only).all()
 print(z[['city','goal','budget','n','delta','single_first','overlap_first','single_only','overlap_only']].to_string(index=False))
 save(z,city+'_paired_review')
if __name__=='__main__':
 for city in sys.argv[1:] or list(META):run(city)
