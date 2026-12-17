"""Run after the first two notebooks in their common output directory."""
import csv, hashlib, statistics as st, re, sys, os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
out=Path(sys.argv[2]) if len(sys.argv)>2 else Path('paper')
t=out/'tables'; f=out/'figures'
for path in (t,f):path.mkdir(parents=True,exist_ok=True)
def read(name):
 with (root/name).open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def write(name,rows):
 with (t/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:csv.writer(file).writerows(rows)
a=read('ALFRED_1000_step_instructions.csv')
texts=[r['text'] for r in a]
assert hashlib.sha256('\n'.join(texts).encode()).hexdigest()=='2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8'
assert len(set(' '.join(x.lower().split()) for x in texts))==len(texts)==1000
write('corpus',[['unit','mean','median','sample_sd','min','max']]+[[unit,st.mean(z),st.median(z),st.stdev(z),min(z),max(z)] for unit,z in [('words',[len(x.split()) for x in texts]),('characters',list(map(len,texts)))]])
print('Alphabetic types:',len(set(re.findall('[a-z]+',' '.join(texts).lower()))))
km='alfred_kmeans_final_results/'
tm='alfred_milestone4_results/'
k=read(km+'kmeans_model_selection.csv')
m=read(tm+'topic_selection_metrics.csv')
for name,rows in [('k_scan',k),('coherence_scan',m),('stability',read(km+'kmeans_seed_stability.csv'))]:write(name,[list(rows[0])]+[list(r.values()) for r in rows])
q=[read(km+'ALFRED_1000_kmeans_assignments.csv')]+[read(tm+x+'_document_topics.csv') for x in ['lda','nmf']]
assert all([i['text'] for i in u]==texts for u in q)
data=[[i['sample_id'],int(i['kmeans_cluster']),float(i['cosine_silhouette']),int(j['dominant_topic']),float(j['topic_weight']),int(h['dominant_topic']),float(h['topic_weight'])] for i,j,h in zip(*q)]
write('classical_assignments',[['id','cluster','silhouette','lda','lda_max','nmf','nmf_max']]+data)
for col,n,title in [(3,6,'lda'),(5,7,'nmf')]:
 mat=[[sum(x[1]==i and x[col]==j for x in data) for j in range(n)] for i in range(3)]
 write('cluster_by_'+title,[['cluster']+list(range(n))]+[[i]+r for i,r in enumerate(mat)])
rows=[['Method','Groups','Measure','Value']]
for name,scan,field in [('k-means',k,'cosine_silhouette'),('LDA',m,'c_v'),('NMF',m,'c_v')]:
 best=max([r for r in scan if r.get('method',name)==name],key=lambda r:float(r[field]))
 rows.append([name,best['k'],'Silhouette ↑' if scan is k else 'Coherence ↑',format(float(best[field]),'.4f')])
# Neural result tables are computed from the verified rerun exports.
neural=Path(__file__).parent/'rerun_results'
with (neural/'assignments.csv').open() as handle:assign=list(csv.DictReader(handle))
assert [int(r['sample_id']) for r in assign]==[int(r['sample_id']) for r in a]
for field,name in [('bert_original','full'),('bert_action','filtered')]:
 ids=[int(r[field]) for r in assign]
 rows.append(['BERTopic, '+name,str(len(set(ids)-{-1})),'Outliers ↓',f'{ids.count(-1)/10:.1f}%'])
write('table_I',rows)
labels=['Navigation','Placement','Opening/closing','Cutting/cleaning','Inspection','Grasping','Device control']
candidate=['moving or navigating to a location','placing or releasing an object','opening or closing a container or appliance','cutting or cleaning an object','looking at or inspecting something','picking up or grasping an object','switching a device on or off']
for mode in ['full','action']:
 with (neural/('zero_scores_'+mode+'.csv')).open() as handle:score=list(csv.DictReader(handle))
 assert len(score)==len(assign)==1000
 for r,v in zip(assign,score):
  best=max(v,key=lambda key:float(v[key]))
  assert float(v[best])>=.5 and best==r['zero_'+mode]
x=[sum(r['zero_full']==label for r in assign) for label in candidate]
y=[sum(r['zero_action']==label for r in assign) for label in candidate]
assert sum(x)==sum(y)==1000
write('table_II',[['Predicted action','Full','Filtered','Change']]+[[l,i,j,f'{j-i:+d}'] for l,i,j in zip(labels,x,y)]+[['Total','1,000','1,000','0']])
S=5
ink='#122c40';blue='#125877';light='#e5edf1'
def start(h):
 global im,d
 im=Image.new('RGB',(250*S,h*S),'white');d=ImageDraw.Draw(im)
def label(x,y,s,size=9,b=False,c=ink,anchor='mm'):
 font=ImageFont.truetype(os.getenv('PAPER_BOLD' if b else 'PAPER_FONT',('arialbd.ttf' if b else 'arial.ttf') if os.name=='nt' else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),round(size*S))
 d.text((x*S,y*S),str(s),font=font,anchor=anchor,fill=c)
def line(v,c=ink,w=.7):d.line(tuple(round(x*S) for x in v),fill=c,width=round(w*S))
def box(x,y,w,h,c):d.rectangle((x*S,y*S,(x+w)*S,(y+h)*S),fill=c)
def save(name):im.save(f/(name+'.png'),dpi=(360,360))
start(116)
for i,(title,detail) in enumerate([('Sample','1,000 distinct ALFRED steps'),('Group','Counts or TF-IDF → LDA, NMF, k-means'),('Compare','Full and filtered text → BERTopic, BART'),('Inspect','Topic terms, paired labels and examples')]):
 j=14+29*i
 if i:line([9,j-23,9,j-7],blue,1)
 d.ellipse((S*2,S*(j-7),S*16,S*(j+7)),fill=blue);label(9,j,i+1,9,True,'white')
 label(21,j,title,9.2,True,anchor='lm');label(69,j,detail,9.1,anchor='lm')
save('fig1_workflow')
start(154)
label(8,10,'Topic coherence (higher is better)',10,True,anchor='lm')
for u in range(4,8):
 v=128-(u-4)*30
 line([30,v,239,v],'#c1c9d0');label(24,v,f'{u/10:.1f}',9,anchor='rm')
for i in range(7):label(32+i*34,139,i+2)
label(133,149,'Number of topics')
for met in ['LDA','NMF']:
 pts=[(32+(int(row['k'])-2)*34,128-(float(row['c_v'])-.4)*300) for row in m if row['method']==met]
 a1=met=='LDA';col=ink if a1 else blue
 for i,(u,v) in enumerate(pts):
  if i:line([*pts[i-1],u,v],col,1.2)
  if a1:box(u-2.2,v-2.2,4.4,4.4,col)
  else:d.ellipse(((u-2.5)*S,(v-2.5)*S,(u+2.5)*S,(v+2.5)*S),fill=col)
 u,v=min(pts,key=lambda pt:pt[1]);label(u-1,v-10,met+' '+('0.5763' if a1 else '0.7192'),9,True,col)
save('fig2_coherence')
start(106)
label(5,10,'Dominant NMF topic by k-means cluster',10,True,anchor='lm')
for j,term in enumerate(['Left','Pick','Sink','Right','Pivot','Fridge','Table']):
 u=51+j*30
 label(u,25,'T'+str(j),8.6,True);label(u,36,term,8.4)
 for i in range(3):
  v=52+i*20
  val=mat[i][j]
  box(u-14,v-9,28,18,blue if val>=100 else '#bcced7' if val>=30 else light)
  label(u,v,val,9,True,'white' if val>=100 else ink)
for i in range(3):label(17,52+i*20,'C'+str(i),9,True)
save('fig3_overlap')


phrase_rows=[]
for phrase in ['turn left','turn right','turn around','turn on']:
 rows=[v for r,v in zip(a,data) if re.search(r'\b'+phrase+r'\b',r['normalized'])]
 phrase_rows.append([phrase,len(rows),sum(v[1]==1 for v in rows),sum(v[3]==3 for v in rows)])
write('phrase_check',[['phrase','documents','cluster_1','lda_topic_3']]+phrase_rows)
