"""Reconstruct the ordered sample from a local ALFRED train directory."""
import sys,csv,json,hashlib
from pathlib import Path
root=Path(sys.argv[1])
file=Path('ALFRED_1000_step_instructions.csv')
manifest=Path(__file__).parent/'00_ALFRED_Sample'/'manifest.csv'
records=[]
with manifest.open(encoding='utf-8-sig') as f:
 for r in csv.DictReader(f):
  doc=json.loads((root/r['file']).read_text('utf8'))
  text=doc['turk_annotations']['anns'][int(r['annotation_id'])]['high_descs'][int(r['step_index'])].strip()
  if hashlib.sha256(text.encode()).hexdigest()!=r.pop('sha256'):
   raise ValueError('Mismatched dataset version or step at sample '+r['sample_id'])
  r.update(text=text,normalized=' '.join(text.lower().split()))
  records.append(r)
digest=hashlib.sha256('\n'.join(r['text'] for r in records).encode()).hexdigest()
if digest!='2b9f06c47b4906a3ab9c42285649bc9bcf71b12748e229e8c865c9e3ce5453f8': raise ValueError('Sample integrity check failed')
with file.open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print(file,digest)
