"""Tests réels MCP et API LangGraph, enregistrés séparément et sans secrets."""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from src.core import CACHE,save,model,trace,configuration_services,sha,resultat_bloque
from src.mcp_client import outils_distants
from src.sav import decoder_mcp

async def mcp():
    tools=await outils_distants('demo')
    assert {t.name for t in tools}=={'get_employee_infos','search'}
    employe=next(t for t in tools if t.name=='get_employee_infos')
    resultat=await employe.ainvoke({'name':'EmployeDemo'})
    agent=create_agent(model(tokens=220),tools,system_prompt='Utilise obligatoirement les outils MCP disponibles. Les informations employés sont fictives.')
    r=await agent.ainvoke({'messages':[HumanMessage('Avec get_employee_infos, donne le salaire fictif et l\'ancienneté de EmployeDemo.')]},{'recursion_limit':10})
    search=next(t for t in tools if t.name=='search')
    recherche=await search.ainvoke({'query':'LangGraph StateGraph documentation officielle'})
    return {'transport':'streamable_http','outils_decouverts':[t.name for t in tools],
            'appel_direct_employe':resultat,'agent_reel':trace(r['messages']),'recherche_reelle':recherche}


async def mcp_web():
    config=configuration_services(['demo','ollama'])
    if not config['cles_presentes']['TAVILY_API_KEY']:
        return {'statut':'bloquee','raison':'TAVILY_API_KEY absente','configuration':config}
    tools=await outils_distants('demo')
    agent=create_agent(model(tokens=300),tools,system_prompt='Appelle search exactement une fois pour la question web, puis cite les liens réellement retournés. Aucune autre source inventée.')
    r=await agent.ainvoke({'messages':[HumanMessage('Recherche la documentation officielle de LangGraph StateGraph avec search.')]},{'recursion_limit':8})
    retours=[m for m in r['messages'] if getattr(m,'name',None)=='search' and m.type=='tool']
    valeurs=[decoder_mcp(m) for m in retours]
    return {'statut':'validee' if len(valeurs)==1 and valeurs[0].get('statut')=='validee' else 'partiellement_validee',
            'transport':'streamable_http','agent_reel':trace(r['messages']),'resultats_outil':valeurs,'configuration':config}

def studio():
    from langgraph_sdk import get_sync_client
    client=get_sync_client(url='http://127.0.0.1:2024')
    assistants=client.assistants.search()
    thread=client.threads.create()
    r=client.runs.wait(thread['thread_id'],'rag_agent',input={'messages':[{'role':'user','content':'Que signifie le code E17 de la PX-200 ?'}],
                        'appels':0,'relectures':0,'image_ref':None,'images_transmises':0})
    return {'api_locale':'validee','assistants':[a['graph_id'] for a in assistants],
        'messages':r.get('messages',[]),'appels':r.get('appels'),'statut_studio_graphique':'non_executee',
        'note':'Une invocation API ne valide pas une interaction dans Studio.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('test',choices=['mcp','mcp_web','studio']);args=parser.parse_args()
    p=CACHE/f'test_{args.test}.json'
    configuration={'services':configuration_services(['studio','ollama'] if args.test=='studio' else ['demo','ollama']),
                   'code':{n:sha(Path(__file__).resolve().parents[1]/n) for n in ['scripts/tester_services.py','src/core.py','src/documentaire.py','src/fidelite.py','src/rag/retrieval.py']}}
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        if old.get('configuration_test')==configuration and not resultat_bloque(old):
            print('Preuve de même configuration réutilisée :',p.name);sys.exit()
    debut=time.perf_counter()
    r=asyncio.run(mcp() if args.test=='mcp' else mcp_web()) if args.test!='studio' else studio()
    r['configuration_test']=configuration
    r['secondes']=time.perf_counter()-debut;save(p,r)
    print('Test réel sauvegardé :',p.name)
