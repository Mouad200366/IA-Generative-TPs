"""Réduire les preuves web privées aux appels, statuts et liens, sans jetons ni extraits."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def parcourir(obj):
    if isinstance(obj,dict):
        yield obj
        for v in obj.values():yield from parcourir(v)
    elif isinstance(obj,list):
        for v in obj:yield from parcourir(v)
    elif isinstance(obj,str) and obj.lstrip().startswith(('{','[')):
        try:yield from parcourir(json.loads(obj))
        except ValueError:pass


def compact(obj):
    retours=[x for x in parcourir(obj) if 'statut' in x and 'resultats' in x]
    liens={}
    for r in retours:
        resultats=r['resultats']
        if isinstance(resultats,dict):resultats=resultats.get('results',[])
        for x in resultats if isinstance(resultats,list) else []:
            if isinstance(x,dict) and x.get('url'):
                liens[x['url']]={'titre':x.get('title'),'url':x['url']}
    return {'statuts_search':sorted({r['statut'] for r in retours}),'liens':list(liens.values())}


def main():
    p=ROOT/'.cache/test_mcp_web.json';d=json.loads(p.read_text(encoding='utf-8'))
    preuve={'statut':d['statut'],'agent_python_reel':True,'transport':'streamable_http',
        'appels':[c for m in d.get('agent_reel',[]) for c in m.get('appels',[])],**compact(d)}
    (ROOT/'docs/validations/mcp_search_agent.json').write_text(json.dumps(preuve,ensure_ascii=False,indent=2),encoding='utf-8')
    p=ROOT/'.cache/n8n_web_execution.json';d=json.loads(p.read_text(encoding='utf-8'));web=compact(d)
    nodes=list(d['data']['resultData'].get('runData',{}))
    ok=d.get('status')=='success' and d.get('finished') and web['statuts_search']==['validee'] and bool(web['liens'])
    preuve={'statut':'validee' if ok else 'partiellement_validee','execution_cli_reelle':True,
        'execution_graphique_validee':False,'workflow':'tp5McpAgentWeb','transport':'httpStreamable',
        'status_execution':d.get('status'),'noeuds_executes':nodes,**web}
    (ROOT/'docs/validations/n8n_search.json').write_text(json.dumps(preuve,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Preuves web réduites : agent Python et n8n ; aucun corps documentaire ni journal sensible publié.')


if __name__=='__main__':main()
