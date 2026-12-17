"""Rebuild Fig. 4 and paired transition table from rerun score files."""
from pathlib import Path
import csv,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source=Path(__file__).parent/'rerun_results'
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('paper')
(out/'figures').mkdir(parents=True,exist_ok=True)
(out/'tables').mkdir(parents=True,exist_ok=True)
labels=['moving or navigating to a location','placing or releasing an object','opening or closing a container or appliance','cutting or cleaning an object','looking at or inspecting something','picking up or grasping an object','switching a device on or off']
short=['Nav.','Place','Open','Clean','Inspect','Grasp','Device']
pred=[]
for view in ['full','action']:
 with (source/('zero_scores_'+view+'.csv')).open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==1000
 pred.append([max(r,key=lambda k:float(r[k])) for r in rows])
mat=np.zeros((7,7),dtype=int)
for a,b in zip(*pred):mat[labels.index(a),labels.index(b)]+=1
assert mat.sum()==1000 and mat.trace()==668
with (out/'tables'/'zero_shot_transitions.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.writer(f);w.writerow(['Full to filtered']+labels)
 for label,r in zip(labels,mat):w.writerow([label]+r.tolist())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,ax=plt.subplots(figsize=(3.47,3.0),layout='constrained')
from matplotlib.colors import PowerNorm
ax.imshow(mat,cmap='Blues',norm=PowerNorm(.4,vmin=0,vmax=mat.max()),aspect='equal')
ax.set_xticks(range(7),short,rotation=45,ha='right')
ax.set_yticks(range(7),short)
ax.set_xlabel('Filtered text');ax.set_ylabel('Full text')
ax.tick_params(length=0)
for i in range(7):
 for j in range(7):ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=9,color='white' if mat[i,j]>=70 else '#122c40')
fig.savefig(out/'figures'/'fig4_transitions.png',dpi=350)
fig.savefig(out/'figures'/'fig4_transitions.pdf')

