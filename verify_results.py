"""Verify packaged results without model downloads. Python standard library only."""
from pathlib import Path
import csv,math,hashlib,json
ROOT=Path(__file__).resolve().parent
def read(rel):
 with (ROOT/rel).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def require(condition,message):
 if not condition:raise ValueError(message)
def main():
 manifest=read('00_ALFRED_Sample/manifest.csv')
 rows=read('rerun_results/assignments.csv')
 gold=read('rerun_results/expert_references.csv')
 require(len(rows)==len(manifest)==len(gold)==1000,'Record count')
 ids=[x['sample_id'] for x in manifest]
 require(len(set(ids))==1000,'Duplicate sample IDs')
 require(ids==[x['sample_id'] for x in rows]==[x['sample_id'] for x in gold],'Row order')
 labels=['moving or navigating to a location','picking up or grasping an object','placing or releasing an object','opening or closing a container or appliance','switching a device on or off','cutting or cleaning an object','looking at or inspecting something']
 names=['Navigation','Grasping','Placement','Opening/Closing','Device Control','Cutting/Cleaning','Inspection']
 short=dict(zip(labels,names))
 mapping={'GotoLocation':'Navigation','PickupObject':'Grasping','PutObject':'Placement','ToggleObject':'Device Control','SliceObject':'Cutting/Cleaning','CleanObject':'Cutting/Cleaning'}
 require(all(x['reference']==mapping.get(x['expert_subgoal'],'UNMAPPED') for x in gold),'Reference mapping')
 keep=[i for i,x in enumerate(gold) if x['reference']!='UNMAPPED']
 require(len(keep)==959,'Coverage')
 expected={x['view']:x for x in read('results/metrics.csv')}
 table=read('results/table_II.csv')[:-1]
 for mode in ['full','action']:
  scores=read('rerun_results/zero_scores_'+mode+'.csv')
  require(len(scores)==1000,'Score rows')
  for row,s in zip(rows,scores):
   require(set(s)==set(labels),'Candidate columns')
   v={k:float(x) for k,x in s.items()}
   require(all(math.isfinite(x) and 0<=x<=1 for x in v.values()),'Invalid score')
   winner=max(v,key=v.get);conf=v[winner]
   require(row['zero_'+mode]==(winner if conf>=.5 else 'uncertain'),'Winner mismatch')
   require(abs(float(row['score_'+mode])-conf)<1e-12,'Confidence mismatch')
   require(int(row['multi_'+mode])==sum(x>=.5 for x in v.values()),'Threshold mismatch')
  correct=sum(short[rows[i]['zero_'+mode]]==gold[i]['reference'] for i in keep)
  require(correct==int(expected[mode]['correct']),'Correct count')
  f1=[]
  for lab in dict.fromkeys(mapping.values()):
   tp=sum(gold[i]['reference']==lab and short[rows[i]['zero_'+mode]]==lab for i in keep)
   fp=sum(gold[i]['reference']!=lab and short[rows[i]['zero_'+mode]]==lab for i in keep)
   fn=sum(gold[i]['reference']==lab and short[rows[i]['zero_'+mode]]!=lab for i in keep)
   f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
  require(abs(sum(f1)/5-float(expected[mode]['macro_f1_supported_5']))<1e-12,'F1 mismatch')
  require(abs(correct/959-float(expected[mode]['accuracy']))<1e-12,'Accuracy mismatch')
  print(mode,correct,'/ 959',f'{correct/959:.4%}','macro-F1',f'{sum(f1)/5:.4f}')
 require(sum(x['zero_full']==x['zero_action'] for x in rows)==668,'Paired agreement')
 for field,topics,outliers in [('bert_original',27,109),('bert_action',22,212)]:
  values=[int(x[field]) for x in rows]
  require(len(set(values)-{-1})==topics and values.count(-1)==outliers,'BERTopic counts')
 for entry in read('CHECKSUMS.csv'):
  require(hashlib.sha256((ROOT/entry['file']).read_bytes()).hexdigest()==entry['sha256'],'Checksum '+entry['file'])
 print('PASS: manifest order, 14,000 scores, primary labels, expert mapping, metrics, BERTopic counts and file checksums.')
 print('Source JSON reconstruction and human-label validation are separate checks; see docs/REPRODUCIBILITY.md.')
if __name__=='__main__':main()

