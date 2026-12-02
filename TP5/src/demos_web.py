"""A4 : vrais moteurs web et REPL limité à deux programmes prédéfinis."""
import os
import subprocess
import sys
import tempfile
from src.core import ROOT,configuration_services
from src.outils import search

def web():
    from ddgs import DDGS
    q='LangGraph StateGraph documentation officielle'
    config=configuration_services()
    tentatives=[]
    for numero in range(1,3):
        try:
            results=list(DDGS(timeout=12).text(q,max_results=3,backend='duckduckgo'))
            tentatives.append({'numero':numero,'resultats':len(results)})
            ddg={'statut':'validee' if results else 'partiellement_validee','resultats':results}
            if results:break
        except Exception as exc:
            tentatives.append({'numero':numero,'erreur':type(exc).__name__})
            ddg={'statut':'bloquee','raison':type(exc).__name__,'resultats':[]}
    ddg['tentatives']=tentatives
    tavily=search.invoke({'query':q})
    return {'requete':q,'duckduckgo':ddg,'tavily':tavily,'configuration_services':config}


PROGRAMMES={'somme':'print(5 + 9)','tri':'a=sorted([6,5,8,3,2]); b=sorted([65,15,8,13,2]); print(a,b,sum(a)+sum(b))'}

def repl_predefini(identifiant='somme'):
    if identifiant not in PROGRAMMES:raise ValueError('Programme prédéfini inconnu ; aucun code libre accepté.')
    code=PROGRAMMES[identifiant]
    # Processus -I, environnement sans clés et répertoire temporaire propre.
    # Ce dispositif n'est PAS une sandbox OS : aucune exécution libre par un agent.
    runner='from langchain_experimental.tools import PythonREPLTool\nprint(PythonREPLTool(sanitize_input=False).invoke('+repr(code)+'))'
    environnement={k:v for k,v in os.environ.items() if k in {'SYSTEMROOT','SystemRoot','WINDIR','TEMP','TMP'}}
    environnement.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    with tempfile.TemporaryDirectory(prefix='repl-fixe-',dir=ROOT/'.cache') as cwd:
        r=subprocess.run([sys.executable,'-I','-c',runner],cwd=cwd,env=environnement,
                         capture_output=True,text=True,encoding='utf-8',timeout=15)
    if len(r.stdout)>4096:raise ValueError('Sortie excessive.')
    return {'programme':identifiant,'code_predefini':code,'returncode':r.returncode,'sortie':r.stdout,
            'statut':'partiellement_validee','execution_libre_agent_validee':False,
            'limite':'Programmes prédéfinis uniquement ; isolation OS complète non garantie. Outil absent des interfaces publiques.'}
