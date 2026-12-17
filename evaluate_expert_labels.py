"""Evaluate a fixed mapping to ALFRED expert subgoals. Run from project root.
python evaluate_expert_labels.py --data-root ../4/json_2.1.0/train --sample code/00_ALFRED_Sample/ALFRED_1000_step_instructions.csv --predictions EE400_Week9_Rerun_Results/week9_predictions.csv --out Final_Report/label_validation
"""
from pathlib import Path
import argparse,csv,json,hashlib,collections,math
def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--sample',type=Path,required=True);p.add_argument('--predictions',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 def read(f):
  with f.open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
 r=read(a.sample);pred=read(a.predictions)
 assert len(r)==len(pred)==1000
 assert hashlib.sha256('\n'.join(x['text'] for x in r).encode()).hexdigest()=='2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8'
 names=['Navigation','Grasping','Placement','Opening/Closing','Device Control','Cutting/Cleaning','Inspection']
 descriptions=['moving or navigating to a location','picking up or grasping an object','placing or releasing an object','opening or closing a container or appliance','switching a device on or off','cutting or cleaning an object','looking at or inspecting something']
 short=dict(zip(descriptions,names))
 mapping={'GotoLocation':'Navigation','PickupObject':'Grasping','PutObject':'Placement','ToggleObject':'Device Control','SliceObject':'Cutting/Cleaning','CleanObject':'Cutting/Cleaning'}
 cache={};records=[];counts=collections.Counter()
 for row,pr in zip(r,pred):
  assert row['sample_id']==pr['sample_id'] and row['text']==pr['text']
  f=a.data_root/row['file']
  if f not in cache:cache[f]=json.loads(f.read_text('utf8'))
  d=cache[f];step=int(row['step_index'])
  assert d['task_id']==row['task_id'] and d['task_type']==row['task_type']
  assert d['turk_annotations']['anns'][int(row['annotation_id'])]['high_descs'][step].strip()==row['text']
  actions=[x for x in d['plan']['high_pddl'] if x['high_idx']==step];assert len(actions)==1
  high=actions[0]['discrete_action']['action'];gold=mapping.get(high,'UNMAPPED')
  low=[x['api_action']['action'] for x in d['plan']['low_actions'] if x['high_idx']==step]
  counts[high]+=1
  records.append(dict(sample_id=row['sample_id'],task_id=row['task_id'],file=row['file'],annotation_id=row['annotation_id'],step_index=step,text=row['text'],task_type=row['task_type'],expert_subgoal=high,reference=gold,low_action_types=' | '.join(dict.fromkeys(low)),full=short[pr['zero_full']],action=short[pr['zero_action']],correct_full='' if gold=='UNMAPPED' else int(short[pr['zero_full']]==gold),correct_action='' if gold=='UNMAPPED' else int(short[pr['zero_action']]==gold)))
 a.out.mkdir(exist_ok=True,parents=True)
 def write(name,rows,keys=None):
  with (a.out/name).open('w',encoding='utf-8-sig',newline='') as h:
   w=csv.DictWriter(h,fieldnames=keys or list(rows[0]));w.writeheader();w.writerows(rows)
 write('aligned_labels_and_predictions.csv',records)
 write('label_mapping.csv',[dict(expert_action=k,count=v,reference=mapping.get(k,'UNMAPPED')) for k,v in counts.items()])
 subset=[x for x in records if x['reference']!='UNMAPPED'];valid=[x for x in names if x in mapping.values()]
 metrics=[];per=[]
 for mode in ['full','action']:
  corr=sum(x[mode]==x['reference'] for x in subset);n=len(subset);ph=corr/n;z=1.96
  center=(ph+z*z/(2*n))/(1+z*z/n);delta=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/(1+z*z/n)
  for lab in names:
   tp=sum(x['reference']==lab and x[mode]==lab for x in subset);fp=sum(x['reference']!=lab and x[mode]==lab for x in subset);fn=sum(x['reference']==lab and x[mode]!=lab for x in subset)
   per.append(dict(view=mode,label=lab,support=tp+fn,predicted=tp+fp,true_positive=tp,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0))
  m=[x for x in per if x['view']==mode and x['label'] in valid]
  metrics.append(dict(view=mode,mapped_n=n,correct=corr,accuracy=ph,macro_f1_supported_5=sum(x['f1'] for x in m)/5,balanced_accuracy=sum(x['recall'] for x in m)/5,wilson_lower=center-delta,wilson_upper=center+delta))
  matrix=[dict(reference=lab,**{v:sum(x['reference']==lab and x[mode]==v for x in subset) for v in names}) for lab in valid]
  write('confusion_'+mode+'.csv',matrix)
 write('metrics.csv',metrics);write('per_class_metrics.csv',per)
 paired=dict(both_correct=sum(x['correct_full']==x['correct_action']==1 for x in subset),full_only=sum(x['correct_full']==1 and x['correct_action']==0 for x in subset),action_only=sum(x['correct_full']==0 and x['correct_action']==1 for x in subset),both_wrong=sum(x['correct_full']==x['correct_action']==0 for x in subset))
 result=dict(exact_matches=len(records),unique_trajectories=len(cache),mapped_n=len(subset),unmapped_n=len(records)-len(subset),counts=dict(counts),metrics=metrics,paired=paired,majority_baseline=sum(x['reference']=='Navigation' for x in subset)/len(subset),macro_definition='Arithmetic mean across 5 reference classes with support. Opening/Closing and Inspection have no high-level reference class. Their predictions remain errors.')
 (a.out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()

