"""Five-place transfer exercises. A saved row stores exactly which sites attained the reported value."""
from common import *
from profiles import ctx,recover
from optimizer import outcomes
from pathlib import Path
import sys,time,argparse

def run(city,spec='core',n=200,start=1):
 opts={'core':(720,720,'pop','locations'),'relaxed':(720,720,'pop','locations'),'hard':(720,720,'pop','locations'),
 'grouping':(720,720,'pop','locations'),'short':(540,720,'pop','locations'),'wide':(1500,1500,'pop','locations'),
 'unmerged':(720,720,'pop','raw'),'age':(720,720,'age','locations'),'tighter':(720,720,'pop','100m'),
 **{v:(720,720,'walk','locations') for v in ('walk','stepfree','walk540','walk1500','decile','links100','rural','rural540','rural1500','ruralair','ruralfree','rurallinks100','roadscore','ruralroadscore','rural960fixed','rural960','densitymatch','districtweights','districtunion','zone7','zoneouter','zonedraw')}}
 if spec not in opts:raise ValueError(spec)
 tag=spec
 layers=('G',) if spec!='grouping' else ('G','G1','G3','shift','buffer','locality')
 levels={'relaxed':(.25,),'hard':(.75,)}.get(spec,(.5,))
 cts=opts[spec]
 name=city if cts==opts['core'] else city+'_'+spec
 d=recover(name)
 ts=time.monotonic()
 f=R/(city+'_'+tag+'_siting.csv')
 progress=L/(f.stem+'.partial')
 def existing():
  if start==1:return []
  source=progress if progress.exists() else f
  frame=pd.read_csv(source,dtype={k:str for k in ['list_code','best_code','solution_code','extra_code']})
  frame=frame[frame.rep<start]
  assert frame.rep.nunique()==start-1
  return frame.to_dict('records')
 items=existing()
 print('START',city,spec,len(d.district),d.cover.shape,n,start,flush=True)
 for i,c in ctx(city,d,layers,n):
  if i<start:continue
  try:
   trial=list(outcomes(tag,city,i,c,levels=levels,all_rates=(spec in ['core','age','walk']),with_sparse=True))
  except Exception as e:
   print('FAILED',city,spec,i,repr(e),flush=True);raise
  items.extend(trial)
  if i%5==0:
   tmp=progress.with_suffix('.writing');pd.DataFrame(items).to_csv(tmp,index=False,float_format='%.14g');tmp.replace(progress)
   print(i,round(time.monotonic()-ts,2),flush=True)
 a=pd.DataFrame(items)
 assert len(a)==n*(len(layers)+3)*len(levels) and not a.duplicated(['menu','rep','mult']).any()
 a.to_csv(f,index=False,float_format='%.14g')
 print(a.groupby('menu')[['joint','guarantee','retained_sparse','retained_dense','total_fraction','positive_floor']].mean().round(4).to_string(),flush=True)
 print('END',city,spec,round(time.monotonic()-ts,2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('city',choices=list(META))
 p.add_argument('spec',nargs='?',default='core')
 p.add_argument('--n',type=int,default=200)
 p.add_argument('--start',type=int,default=1)
 a=p.parse_args()
 run(a.city,a.spec,a.n,a.start)
