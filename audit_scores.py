"""Compare raw and thresholded predictions from a new Week 9 run."""
import pandas as pd
import hashlib
from pathlib import Path
df=pd.read_csv('week9_predictions.csv')
assert hashlib.sha256('\n'.join(df.text).encode()).hexdigest()=='2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8'
for tag in ['full','action']:
 scores=pd.read_csv('zero_scores_'+tag+'.csv')
 assert scores.shape==(1000,7) and not scores.isna().any().any()
 df['raw_'+tag]=scores.idxmax(axis=1)
 df['filtered_'+tag]=df['raw_'+tag].where(scores.max(axis=1)>=.5,'uncertain')
 assert df['filtered_'+tag].equals(df['zero_'+tag])
for mode in ['raw','filtered']:
 a,b=df[mode+'_full'],df[mode+'_action']
 print(mode,'matches (including joint abstentions):',a.eq(b).sum())
 print(pd.concat([a.value_counts(),b.value_counts()],axis=1).fillna(0))
 pd.crosstab(a,b).to_csv('transition_'+mode+'.csv')
for col in ['bert_original','bert_action']:
 print(col,'topics',df.loc[df[col]!=-1,col].nunique(),'outlier rate',df[col].eq(-1).mean())
