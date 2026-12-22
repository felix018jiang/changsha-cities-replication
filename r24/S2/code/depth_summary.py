"""Paired differences in number of address reviews, keeping opening limits separate."""
from common import *
import sys
def run(city):
 frame=read(city+'_depth')
 proof=read(city+'_depth_audit')
 keys=['city','rep','goal','menu','first']
 assert len(proof.merge(frame,on=keys,validate='1:1'))==len(proof)==len(frame)
 out=[]
 for (goal,more),z in frame.groupby(['goal',frame.increase.gt(0)]):
  ranks=z.pivot(index='rep',columns='menu',values='first')
  assert not ranks.isna().any().any()
  for menu,g in z.groupby('menu'):
   f=ranks[menu];diff=f-ranks.D
   out.append(dict(city=city,goal=goal,budget='added' if more else 'original',menu=menu,
    n=len(g),pool=g.pool.max(),cap=g.original_reviews.median(),openings=g.openings.median(),
    first=f.median(),q1=f.quantile(.25),q3=f.quantile(.75),share=g.share.median(),
    at_cap=g.at_original.sum(),earlier=(diff<0).sum(),later=(diff>0).sum(),same=(diff==0).sum(),
    difference=diff.median(),mean_shift=diff.mean(),mean_share_shift=100*diff.mean()/g.pool.max(),
    earliest=diff.min(),latest=diff.max(),beyond=g['tail'].max()))
 a=pd.DataFrame(out)
 assert (a.n==a.earlier+a.later+a.same).all()
 save(a,city+'_depth_summary')
 print(city)
 print(a[['goal','budget','menu','n','openings','first','at_cap','earlier','same','later','difference']].to_string(index=False))
if __name__=='__main__':
 for c in sys.argv[1:] or ['Circles',*META]:run(c)
