"""Call from the final cell of the LDA/NMF notebook: %run -i supplement.py"""
import csv
from pathlib import Path
target=Path('paper/tables')
target.mkdir(exist_ok=True,parents=True)
for meth,num in [('LDA',6),('NMF',7)]:
    est,weights,keys=models[(meth,num)]
    vocab=(tfv if meth=='NMF' else ctv).get_feature_names_out()
    with (target/(meth+'_weights.csv')).open('w',encoding='utf8',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['topic','term','weight','scored'])
        for component,row in enumerate(est.components_):
            for word in keys[component]:
                writer.writerow([component,word,row[np.where(vocab==word)[0][0]],int(word in dictionary.token2id)])
