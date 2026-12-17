"""Copy original notebooks and the fixed CSV to a common run directory."""
from pathlib import Path
import argparse,shutil,hashlib,csv
def main():
 p=argparse.ArgumentParser();p.add_argument('--sample',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('run'));a=p.parse_args()
 root=Path(__file__).resolve().parent
 with a.sample.open(encoding='utf-8-sig') as f:texts=[r['text'] for r in csv.DictReader(f)]
 if len(texts)!=1000 or hashlib.sha256('\n'.join(texts).encode()).hexdigest()!='2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8':raise ValueError('Wrong sample')
 files=[p for folder in ['01_kMeans','02_LDA_NMF','03_BERTopic_ZeroShot'] for p in (root/folder).glob('*.ipynb')]
 files+=[a.sample,root/'supplement.py',root/'audit_scores.py']
 targets=[a.out/('ALFRED_1000_step_instructions.csv' if p==a.sample else p.name) for p in files]
 if any(p.exists() for p in targets):raise FileExistsError('Use a new output folder to preserve existing runs.')
 a.out.mkdir(parents=True,exist_ok=True)
 for src,dst in zip(files,targets):shutil.copyfile(src,dst)
 print('Prepared',a.out.resolve())
if __name__=='__main__':main()

