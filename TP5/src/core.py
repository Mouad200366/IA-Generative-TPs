"""Configuration locale, preuves observables et modèles réutilisés."""
import hashlib
import json
import os
import time
import inspect
import socket
from urllib.parse import urlsplit
from pathlib import Path

from dotenv import load_dotenv,dotenv_values
from langchain_ollama import ChatOllama

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / '.env', override=False)
os.environ.setdefault('LANGSMITH_TRACING', 'false')
CACHE = ROOT / '.cache'
CACHE.mkdir(exist_ok=True)
MODEL = os.getenv('TP5_MODEL', 'qwen3-vl:4b-instruct-q4_K_M')
SECOND_MODEL = os.getenv('TP5_SECOND_MODEL', 'llama3.2:1b')
TEXT_MODEL = os.getenv('TP5_TEXT_MODEL', 'qwen2.5:7b')


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8', newline='\n')
    tmp.replace(p)


def receipt(service,outil,arguments):
    """Preuve locale d'un appel serveur ; ne conserver que l'empreinte des arguments."""
    from datetime import datetime,timezone
    r={'service':service,'outil':outil,'date_utc':datetime.now(timezone.utc).isoformat(),
       'arguments_sha256':hashlib.sha256(json.dumps(arguments,sort_keys=True).encode()).hexdigest()}
    with (CACHE/f'mcp_{service}_appels.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(r)+'\n')


def model(name=None, tokens=650):
    return ChatOllama(model=name or MODEL, base_url=os.getenv('OLLAMA_BASE_URL','http://127.0.0.1:11434'),
        temperature=0, seed=42, num_ctx=8192, num_predict=tokens, keep_alive='10m',
        client_kwargs={'timeout':180}, async_client_kwargs={'timeout':180})


def trace(messages):
    """Messages publics et appels observables, sans champ de raisonnement privé."""
    return [{'type': m.type, 'contenu':m.content, 'outil':getattr(m,'name',None),
             'appels':getattr(m,'tool_calls',[]), 'tool_call_id':getattr(m,'tool_call_id',None)}
            for m in messages]


def configuration_services(services=()):
    """Disponibilité et configuration non secrète ; aucune valeur ni empreinte de clé."""
    local=dotenv_values(ROOT/'.env')
    for cle in ['TAVILY_API_KEY','LANGSMITH_API_KEY']:
        if local.get(cle):os.environ[cle]=local[cle]
    urls={'ollama':os.getenv('OLLAMA_BASE_URL','http://127.0.0.1:11434'),
          'demo':os.getenv('TP5_MCP_DEMO_URL','http://127.0.0.1:24000/mcp'),
          'rag':os.getenv('TP5_MCP_RAG_URL','http://127.0.0.1:24001/mcp'),
          'studio':'http://127.0.0.1:2024'}
    resultat={'cles_presentes':{k:bool(os.getenv(k)) for k in ['TAVILY_API_KEY','LANGSMITH_API_KEY']},
              'modeles':[MODEL,SECOND_MODEL,TEXT_MODEL],'services':{}}
    for nom in services:
        url=urls[nom];p=urlsplit(url)
        try:
            with socket.create_connection((p.hostname,p.port or 80),timeout=.4):disponible=True
        except OSError:disponible=False
        resultat['services'][nom]={'url':url,'port_accessible':disponible}
    return resultat


def resultat_bloque(obj):
    if isinstance(obj,dict):
        return obj.get('statut') in {'bloquee','non_executee','echec'} or any(resultat_bloque(v) for v in obj.values())
    if isinstance(obj,list):return any(resultat_bloque(v) for v in obj)
    return False


def experiment(name, fonction, dependances=(),services=()):
    """Réutiliser une preuve de même code et configuration au lieu de rappeler le LLM."""
    dependances=list(dependances)
    if 'src/documentaire.py' in dependances:
        dependances+=['src/fidelite.py','src/demos_langchain.py']
    configuration={'code':inspect.getsource(fonction),'modele':MODEL,'second_modele':SECOND_MODEL,
                   'dependances':{n:sha(ROOT/n) for n in dependances}}
    if 'src/documentaire.py' in dependances:
        configuration['modele_texte']=TEXT_MODEL
        configuration['ollama_url']=os.getenv('OLLAMA_BASE_URL','http://127.0.0.1:11434')
    if services:configuration['services']=configuration_services(services)
    signature = hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    p = CACHE/'experiences'/f'{name}.json'
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        if old.get('signature')==signature and not resultat_bloque(old.get('resultat')):
            return old
    debut=time.perf_counter()
    r=fonction()
    result={'signature':signature,'nom':name,'resultat':r,'secondes':time.perf_counter()-debut,'execution_reelle':True}
    save(p,result)
    with (ROOT/'PROGRESS.md').open('a',encoding='utf-8') as f:
        f.write(f'\n- Expérience {name} exécutée et sauvegardée ({result["secondes"]:.2f} s).\n')
    return result
