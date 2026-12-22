"""Produce the statistical and conceptual figures and a machine-readable display record."""
from evidence import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,Patch,FancyArrowPatch
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
ink='#132c3c';teal='#026b6a';rust='#ba431c';gray='#567080';pale='#d9e6eb';light='#e9f0f2';blue='#356891';gold='#cf843a'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':pale,'axes.axisbelow':True,'ytick.major.size':0,'xtick.major.size':0,'ytick.major.pad':7,'xtick.major.pad':6,'legend.frameon':False})
D=B/'data';audit={}
def start(k,ht):
 global key
 key=str(k);audit[key]=[]
 return plt.figure(figsize=(10,ht))
def num(k,style=''):
 v=fmt(k,style);audit[key].append((k,style,v));return v
def val(k):return F[k][0]
def panel(f,x,y,l,title):
 f.text(x,y,l,fontsize=13.2,fontweight='bold',color=rust,va='center')
 f.text(x+.031,y,title,fontsize=12.1,fontweight='bold',va='center')
def finish(f):
 f.canvas.draw()
 for t in f.findobj(mpl.text.Text):
  if t.get_visible() and t.get_text():
   assert not re.search('[一-龥]',t.get_text())
   a=t.get_window_extent(f.canvas.get_renderer())
   if a.x0<0 or a.y0<0 or a.x1>f.bbox.width or a.y1>f.bbox.height:print('Check figure',key,t.get_text())
 f.savefig(O/'Figures'/('Fig_'+key+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Author':''})
 f.savefig(W/'artwork'/('Fig_'+key+'.png'),dpi=330)
 plt.close(f)
def framework():
 f=start(1,4.95)
 ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
 def t(x,y,s,**kw):ax.text(x,y,s,va='center',**kw)
 nodes=[('Residential need','Who lacks a service\nwithin walking reach?'),('Recruitment','Which addresses enter\nreview together?'),('Site selection','Can one plan deliver\nboth commitments?'),('Refusal','Can the city choose\nagain after a loss?')]
 for i,(title,sub) in enumerate(nodes):
  x=.121+i*.252
  ax.add_patch(Rectangle((x-.11,.655),.22,.315,fc=light if i!=1 else '#d8eeeb',ec='none'))
  t(x,.896,title,weight='bold',fontsize=12.3,ha='center',color=teal if i==1 else ink)
  t(x,.76,sub,ha='center',fontsize=10.6,linespacing=1.42)
  if i:ax.add_patch(FancyArrowPatch((x-.147,.815),(x-.106,.815),mutation_scale=14,color=teal,arrowstyle='-|>',lw=1.65))
 t(.016,.555,'If a commitment fails',weight='bold',fontsize=12)
 t(.427,.555,'Diagnosis',weight='bold',fontsize=12)
 t(.742,.555,'Planning response',weight='bold',fontsize=12)
 for i,(a,b,c) in enumerate([('Another selection works on this list','Selection failure','Change the openings'),('Only a wider list works','Shortlist exclusion','Reopen invitations'),('Even the full pool falls short','Structural supply deficit','Check budget and supply')]):
  y=.414-.155*i
  ax.plot([.015,.985],[y+.08]*2,color=pale,lw=1)
  t(.016,y,a,fontsize=11.1);t(.427,y,b,weight='bold',color=[teal,blue,rust][i],fontsize=11.1);t(.742,y,c,fontsize=11)
 finish(f)
def bars(f,box,names,ks,colors,mx,ticks,unit='',styles=None,percent=False):
 a=f.add_axes(box);y=np.arange(len(ks))[::-1]
 a.set_xlim(0,mx);a.set_yticks(y,names);a.set_xticks(ticks);a.grid(axis='x',color=light)
 a.set_ylim(-.52,len(ks)-.48)
 for i,(v,k,c) in enumerate(zip(y,ks,colors)):
  weight=val(k);a.barh(v,weight,color=c,height=.46)
  if weight==0:a.scatter([0],[v],marker='|',s=115,c=c,lw=2,clip_on=False)
  a.text(weight+.021*mx,v,num(k,styles[i] if styles else '')+('%' if percent else ''),va='center',weight='bold',color=c,fontsize=11)
 a.set_xlabel(unit,labelpad=8)
 return a
def group():
 f=start(3,4.18)
 panel(f,.012,.928,'A','Districts omitted from the initial plan');panel(f,.518,.928,'B','Both benchmarks attained')
 a=f.add_axes([.148,.36,.312,.414]);a.set(xlim=(0,200),yticks=[1,0],yticklabels=['Missing type','Priority count'],xticks=[0,50,100,150,200])
 a.set_xlabel('Partitions',labelpad=7)
 for y,s in [(1,'A'),(0,'B')]:
  x=0
  for col,c in zip(['switch','blocked'],[teal,rust]):
   k=s+col;z=val(k)
   a.barh(y,z,height=.46,left=x,color=c)
   a.text(x+z/2,y,num(k),fontsize=10,fontweight='bold',color='white',ha='center',va='center');x+=z
 a.set_ylim(-.58,1.58)
 f.legend(handles=[Patch(color=teal,label='A site switch can include all districts'),Patch(color=rust,label='New invitations needed')],loc='lower left',bbox_to_anchor=(.025,.006),fontsize=10.4)
 bars(f,[.678,.262,.31,.546],['Grouped','Individual','Nominations','Open review'],['sGsplit','sDsplit','sNsplit','sOsplit'],[rust,blue,teal,gray],155,[0,40,80,120],'Partitions with opposing advantages')
 finish(f)
def refusals():
 f=start(4,4.35)
 panel(f,.013,.93,'A','Meeting the total and district minimum');panel(f,.533,.93,'B','After revising nominations')
 a=f.add_axes([.15,.293,.34,.505]);a.set(yticks=range(4),yticklabels=['Open review','Nominations','Individual','Grouped'],xlim=(0,205),xticks=[0,50,100,150,200],ylim=(-.5,3.5));a.set_xlabel('Positive-minimum partitions');a.grid(axis='x',color=light)
 for y,m in enumerate('ONDG'):
  for suffix,c,offset in [('yes',gray,.146),('safe',teal,-.146)]:
   k='s'+m+suffix;z=val(k)
   a.barh(y+offset,z,height=.238,color=c);a.text(z+3,y+offset,num(k),fontsize=10,va='center',color=c,weight='bold')
 f.legend(handles=[Patch(color=gray,label='Initial'),Patch(color=teal,label='After any single refusal')],bbox_to_anchor=(.267,.032),loc='lower center',ncol=2,fontsize=10.3)
 bars(f,[.708,.293,.277,.505],['Original list','Revised list','Open review'],['sNsafe','revised','sOsafe'],[gray,teal,blue],110,[0,25,50,75,100],'Protected partitions')
 f.text(.759,.073,'Median replacements on repairable lists   '+num('edmed'),fontsize=10.2,ha='center',weight='bold',color=teal)
 finish(f)
def denominators():
 f=start(5,3.85);labels=['Centres','Towns','Rural'];co=[gray,blue,rust]
 for i,(title,t,mx,ticks,dig) in enumerate([('Among residents with one option','sole_pct',73,[0,15,30,45,60],'1'),('Among all older residents','all_pct',1.69,[0,.3,.6,.9,1.2],'2')]):
  panel(f,.018+.51*i,.918,'AB'[i],title)
  bars(f,[.117+.506*i,.265,.36,.52],labels,[k+'d'+t for k in ['urban','town','rural']],co,mx,ticks,'Share dependent on an omitted site (%)',[dig]*3,True)
 finish(f)
def institutions():
 f=start(6,5.28)
 panel(f,.013,.944,'A','Nanchang County');panel(f,.51,.944,'B','Wuhan development zone')
 f.text(.014,.842,'Areas with subsidised visits',weight='bold',fontsize=11.6)
 bars(f,[.172,.598,.278,.213],['By area','By site','Nominations'],['ncGareas','ncDareas','ncNareas'],[gray,blue,teal],6,[0,1,2,3,4,5])
 f.text(.014,.45,'Lists meeting volume and assessment tests',weight='bold',fontsize=11.3)
 bars(f,[.172,.163,.278,.229],['No history test','Full history','One exception'],['noachievable','historyachievable','historyplans'],[gray,rust,teal],280,[0,50,100,150,200,250])
 a=f.add_axes([.603,.205,.337,.578])
 a.set(xlabel='Older residents within a 15-minute walk',xlim=(0,630),ylim=(0,11000),xticks=[0,150,300,450,600],yticks=[0,2500,5000,7500,10000]);a.set_ylabel('Approved visits in 2025',labelpad=8);a.grid(color=light)
 a.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:,.0f}'))
 for i,(_,r0) in enumerate(ew.iterrows()):
  k=r0.code;c=rust if i==0 else teal
  a.scatter(r0.walk,r0.volume,s=84,c=c,ec='white',lw=.7,zorder=4)
  label='Biguiyuan' if i==0 else k
  a.annotate(label+'  '+num(k+'walk')+' / '+num(k+'volume'),(r0.walk,r0.volume),xytext=((-4 if i==4 else 6),10),textcoords='offset points',ha='right' if i==4 else 'left',color=c,fontsize=9.9,weight='bold')
 f.text(.77,.048,'Labels give residents / visits',ha='center',fontsize=10.4,color=gray)
 finish(f)
def priorities():
 f=start('S1',4.4)
 for i,(a,x,hd) in enumerate([('s',.01,'Without all four services (Z)'),('m',.51,'Without meal access (M)')]):
  panel(f,x,.93,'AB'[i],hd)
  bars(f,[x+.146,.258,.316,.546],['Grouped','Individual','Nominations','Open review'],[a+m+'all' for m in 'GDNO'],[rust,blue,teal,gray],235,[0,50,100,150,200],'Partitions meeting both targets')
 finish(f)
tones=['#d7e8d6','#de953c','#34516f']
def context(ax):
 with np.load(D/'display_only.npz',allow_pickle=False) as z:
  image=z['land'];extent=z['extent']
  lines={k:z[k] for k in z.files if k not in ['extent','land']}
 ax.imshow(image,extent=extent,origin='lower',cmap=ListedColormap(['white',*tones,'#e6f2fc']),vmin=-.5,vmax=4.5,interpolation='nearest',rasterized=True,zorder=0)
 for c,xy in lines.items():
  if not c.startswith('circles_'):ax.plot(*xy,color='#768993',lw=.61,zorder=3)
 for shade,width,z in [('white',1.84,4),('#962f2c',.9,5)]:
  for c,xy in lines.items():
   if c.startswith('circles_'):ax.plot(*xy,color=shade,lw=width,zorder=z)
 for c,z in dict(Wuhan=(-58,275,0,257),Changsha=(-124,76,-125,3),
                 Xiangtan=(-188,-164,-162,-103),Zhuzhou=(66,-201,-20,-181),
                 Nanchang=(184,109,185,50)).items():
  u,v,m,n=z
  ax.annotate(c,xy=(m,n),xytext=(u,v),ha='center',va='center',fontsize=10.3,fontweight='bold',
       arrowprops=dict(arrowstyle='-',color=gray,lw=.73,shrinkB=0),zorder=9)
 ax.plot([-217,-117],[226,226],c=ink,lw=1.5,solid_capstyle='butt')
 for k in (-217,-117):ax.plot([k,k],[221,232],lw=.9,c=ink)
 ax.text(-167,243,'100 km',fontsize=9,ha='center')
 ax.annotate('',xy=(232,291),xytext=(232,230),arrowprops=dict(facecolor=ink,edgecolor=ink,width=1.15,headwidth=6.5,headlength=9))
 ax.text(232,294,'N',ha='center',va='bottom',fontsize=9.8,fontweight='bold')
 ax.set(xlim=extent[:2],ylim=extent[2:])
 ax.set_aspect('equal');ax.set_axis_off()
def atlas():
 f=start('S2',5.8)
 panel(f,.01,.95,'A','Municipal study areas');panel(f,.512,.95,'B','Access by settlement type')
 context(f.add_axes([.00,.116,.5,.773]))
 a=f.add_axes([.657,.248,.305,.57]);a.set(xlim=(-2,80),ylim=(-.5,4.5),yticks=range(5),yticklabels=cities[::-1]);a.grid(axis='x',color=light)
 for i,k in enumerate(['rural','town','urban']):
  for j,city in enumerate(cities):
   name=city+k
   if name not in F:fields('U/municipal_sample • '+city,city,sample.loc[city],k)
   a.scatter(val(name),4-j+(i-1)*.16,marker=['o','s','^'][i],s=68,color=tones[i],ec=ink,lw=.4)
   num(name,'2')
 a.set_xlabel('Older residents within reach (%)',labelpad=8)
 f.legend(handles=[Patch(fc=t,label=g) for g,t in zip(['Rural','Town or semi-dense','Urban centre'],tones)]+[Patch(fc='#e6f2fc',label='Water'),Line2D([],[],color='#962f2c',lw=1.6,label='Living circles')],loc='lower center',bbox_to_anchor=(.5,.014),ncol=5,columnspacing=1.32,handlelength=1.4,handletextpad=.45,fontsize=10)
 finish(f)
def frontier():
 f=start('S3',4.65)
 a=f.add_axes([.116,.22,.85,.695])
 for city,c,ls in [('Changsha',teal,'-'),('Nanchang',rust,'--')]:
  g=u(city+'_floor_gaps').query('menu=="N" and level<=5').sort_values('level')
  assert len(g)==500 and g.unresolved.eq(0).all() and g.passes.equals(g.passes_upper)
  a.step(g.level,g.passes,c=c,ls=ls,lw=2.3,label=city,where='post')
  a.scatter(2,val(city+'passes'),c=c,s=66,zorder=4)
  a.annotate(num(city+'passes'),(2,val(city+'passes')),xytext=(4,10 if city=='Changsha' else -18),textcoords='offset points',weight='bold',color=c)
 a.set(xlim=(0,5),ylim=(-4,209),xlabel='Common minimum gain per thousand unserved residents',ylabel='Successful district nomination lists');a.grid(color=light);a.legend(loc='upper right')
 finish(f)
def sensitivity():
 f=start('S4',4.05)
 panel(f,.01,.925,'A','Hannan street connection');panel(f,.5,.925,'B','Changsha rural walking reach')
 bars(f,[.134,.29,.323,.469],['100 m cap','101 m cap'],['hn100served','hn101served'],[rust,teal],45,[0,10,20,30,40],'Older residents with access')
 bars(f,[.632,.29,.337,.469],['15 minutes','20 minutes'],['ruralrural_pct','rural960rural_pct'],[gray,blue],7.1,[0,2,4,6],'Rural older residents with access (%)',['2','2'],True)
 finish(f)
if __name__=='__main__':
 framework();group();refusals();denominators();institutions();priorities();atlas();frontier();sensitivity()
 audit['2']=[(k,'1',fmt(k,'1')) for k in ['djpct','clpct']]
 (W/'checks/figures.json').write_text(json.dumps(audit,indent=2))
