"""Tentative authentique d'accès aux transcriptions, sans prétendre visionner les vidéos."""
import concurrent.futures
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,save
from youtube_transcript_api import YouTubeTranscriptApi
import requests

VIDEOS=['Py_pgBfIbu0','knU0fSNOo9M','RVUyZ9yVthk','LTVHV8JLY8E','Uv68wa74uv0','VUbNj19QZE0']

class SessionBornee(requests.Session):
    def request(self,*args,**kwargs):kwargs.setdefault('timeout',15);return super().request(*args,**kwargs)

def lire(ident):
    p=ROOT/'.cache/transcriptions'/f'{ident}.json'
    if p.exists():return json.loads(p.read_text(encoding='utf-8'))
    try:
        t=YouTubeTranscriptApi(http_client=SessionBornee()).fetch(ident,languages=['fr','en'])
        r={'video':ident,'statut':'accessible','langue':t.language_code,'transcription':t.to_raw_data()}
    except Exception as exc:r={'video':ident,'statut':'inaccessible','raison':type(exc).__name__}
    save(p,r);return r

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:r=list(pool.map(lire,VIDEOS))
    save(ROOT/'.cache/acces_videos.json',[{k:v for k,v in x.items() if k!='transcription'} for x in r])
    print(json.dumps([{k:v for k,v in x.items() if k!='transcription'} for x in r],ensure_ascii=False,indent=2))
