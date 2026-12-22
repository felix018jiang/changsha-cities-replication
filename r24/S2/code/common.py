"""Paths and assertions for the five-city register comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import json,hashlib
W=Path(__file__).resolve().parents[1]
S,D,R,L,A,V=(W/i for i in ['sources','data','results','log','artwork','review'])
OLD=W.parent/'S1'
for folder in [D,R,L,V,A]:folder.mkdir(exist_ok=True,parents=True)
META={
 'Changsha':(430100,32649,'长沙'),
 'Zhuzhou':(430200,32649,'株洲'),
 'Xiangtan':(430300,32649,'湘潭'),
 'Wuhan':(420100,32650,'武汉'),
 'Nanchang':(360100,32650,'南昌')}
def digest(file):
 with open(file,'rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def die(msg):
 raise ValueError(msg)
def jsonload(file):return json.loads(Path(file).read_text(encoding='utf-8'))
def dump(report,path):Path(path).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def save(df,stem,folder=R):
 df.to_csv(folder/(stem+'.csv'),float_format='%.12g',index=False)
def read(stem,folder=R,**kwargs):return pd.read_csv(folder/(stem+'.csv'),**kwargs)
def prop(x,y):
 return np.divide(np.asarray(x,dtype=float),np.asarray(y,dtype=float),out=np.full(np.broadcast(x,y).shape,np.nan),where=np.asarray(y)>0)*100.
