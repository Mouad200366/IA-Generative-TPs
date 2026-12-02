import sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import CACHE,save
from src.documentaire import rag_multimodal_local

if __name__=='__main__':
    p=CACHE/'probe_rag_revision.json'
    if not p.exists():
        debut=time.perf_counter()
        r=rag_multimodal_local('Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?','img_px200_01')
        r['secondes']=time.perf_counter()-debut;save(p,r)
    r=json.loads(p.read_text(encoding='utf-8'))
    print(json.dumps({k:v for k,v in r.items() if k not in {'traces','preuves_recuperees'}},ensure_ascii=False,indent=2))
