"""Synthèse des preuves réellement disponibles, sans relancer de modèle."""
import importlib.metadata
import json
import re
import sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,CACHE,save,sha,TEXT_MODEL

def lire(p,defaut=None):
    return json.loads(p.read_text(encoding='utf-8-sig')) if p.exists() else defaut

def preuve(n):return lire(CACHE/'experiences'/f'{n}.json',{}).get('resultat')

def statut(ok):return 'validee' if ok else 'non_executee'

def main():
    exigences={}
    def ajouter(id,etat,preuve,limite=''):
        exigences[id]={'statut':etat,'preuve':preuve,'limite':limite}
    simple=preuve('a1_a3')
    ajouter('A1',statut(bool(simple)),'docs/validations/a1_a3.json')
    ajouter('A2','validee' if simple and simple['memoire_retrouvee'] and simple['threads_isoles'] else 'partiellement_validee','docs/validations/a1_a3.json')
    ajouter('A3',statut(bool(simple and any(m['type']=='tool' for m in simple['outils']))),'docs/validations/a1_a3.json')
    web=lire(CACHE/'web_reel_complet.json',{})
    ajouter('A4_DDGS',web.get('duckduckgo',{}).get('statut','non_executee'),'docs/validations/web.json')
    ajouter('A4_Tavily',web.get('tavily',{}).get('statut','non_executee'),'docs/validations/web.json','Une clé absente ou une erreur réseau n\'est jamais remplacée par une réponse inventée.')
    ajouter('A4_REPL','partiellement_validee' if (CACHE/'repl_predefini.json').exists() else 'non_executee','docs/validations/repl.json','Deux programmes prédéfinis seulement ; exécution libre et isolation OS complète non validées.')
    mw=preuve('a5_middlewares')
    ajouter('A5_modeles',statut(bool(mw and len(set(mw['modeles_selectionnes']))==2)),'docs/validations/a5_middlewares.json')
    ajouter('A5_prompt',statut(bool(mw and len(set(mw['prompts_effectifs']))==2)),'docs/validations/a5_middlewares.json')
    ajouter('A5_erreur',statut(bool(mw and any(m['type']=='tool' and 'ZeroDivisionError' in str(m['contenu']) for m in mw['erreur_reelle']))),'docs/validations/a5_middlewares.json')
    ajouter('A5_guardrails',statut(bool(preuve('a5_guardrails'))),'docs/validations/a5_guardrails.json')
    ajouter('A5_HITL',statut(bool(preuve('a5_hitl'))),'docs/validations/a5_hitl.json','Décisions humaines simulées dans le test, interruptions et reprises réelles ; aucun email envoyé.')
    ajouter('A6','partiellement_validee' if preuve('a6_rag') else 'non_executee','docs/validations/a6_rag.json','Recherche hybride, mémoire et restitution extractive ; limites de sélection sémantique dans relecture_rag.json.')
    ajouter('B1',statut(all(preuve(n) for n in ['b1_bases','b1_agent','b1_hitl'])),'docs/validations/b1_bases.json')
    ajouter('B2','partiellement_validee' if preuve('b2_rag') else 'non_executee','docs/validations/b2_rag.json','Graphe et budget testés ; les citations exactes sont vérifiées sans promettre une exhaustivité sémantique.')
    studio=lire(CACHE/'test_studio.json',{})
    ajouter('B3_API',studio.get('api_locale','non_executee'),'docs/validations/studio_api.json')
    ui=lire(CACHE/'validation_navigateur.json',{})
    ajouter('B3_Studio',ui.get('studio',{}).get('statut','non_executee'),'docs/validations/navigateur.json','Une invocation API seule ne valide pas le parcours Studio.')
    ajouter('B4_Streamlit',ui.get('streamlit',{}).get('statut','non_executee'),'docs/validations/navigateur.json')
    mcp=lire(CACHE/'test_mcp.json',{})
    ajouter('C1',statut(set(mcp.get('outils_decouverts',[]))=={'get_employee_infos','search'}),'docs/validations/mcp_python.json')
    inspector=lire(CACHE/'inspector_validation.json',{})
    ajouter('C2',inspector.get('statut','non_executee'),'docs/validations/inspector.json','Validation CLI distincte d\'une validation graphique.')
    ajouter('C3',statut(bool(mcp.get('agent_reel'))),'docs/validations/mcp_python.json')
    n8n=lire(CACHE/'n8n_validation.json',{})
    ajouter('C4',n8n.get('statut','non_executee'),'docs/validations/n8n.json','Workflow importé et exécuté en CLI ; interface n8n non revendiquée comme validée.')
    for cle,nom in [('C2_search','inspector_search'),('C3_search','mcp_search_agent'),('C4_search','n8n_search')]:
        externe=lire(ROOT/'docs/validations'/f'{nom}.json',{})
        ajouter(cle,externe.get('statut','non_executee'),f'docs/validations/{nom}.json','Résultats web bruts conservés seulement localement ; preuve publique limitée aux liens et appels observés.')
    ajouter('D1',statut((ROOT/'data/registres/provenance.json').exists()),'data/registres/provenance.json','Ressources entièrement fictives et originales, sans licence de réutilisation attribuée.')
    ajouter('D2',statut(bool(preuve('recherche_multimodale'))),'docs/validations/recherche_multimodale.json','Les PNG reprennent les pictogrammes des rendus de page indexés, sans identité pixel à pixel ; contrôle de cohérence, pas de généralisation.')
    sav=lire(ROOT/'docs/evaluation_sav.json',{})
    ajouter('D3','partiellement_validee' if sav else 'non_executee','docs/evaluation_sav.json','Les appels MCP sont réels ; la fidélité des réponses du service documentaire reste imparfaite.')
    garanties=[c for c in sav.get('cas',[]) if c['cas'].get('agent')=='agent_garantie']
    ajouter('D4','validee' if garanties and all(c.get('tous_controles_structurels') for c in garanties) else 'non_executee','docs/evaluation_sav.json','Véritable appel outil ; restitution déterministe des statuts, dates et conditions, sans déduire une absence de garantie du format invalide.')
    structure=sav.get('cas',[])
    routes=bool(structure) and all(c.get('controles_structurels',{}).get('categorie') and c.get('controles_structurels',{}).get('agent') and c.get('controles_structurels',{}).get('routage_exclusif') and c.get('controles_structurels',{}).get('terminaison') for c in structure)
    ajouter('D5','validee' if routes else 'partiellement_validee','docs/evaluation_sav.json')
    ajouter('D6','validee' if sav.get('relecture') and len(structure)==13 else 'non_executee','docs/relecture_semantique_sav.json','Évaluation effectuée avec écarts conservés : tests structurels et relecture qualitative distincts ; ce statut ne signifie pas que toutes les réponses sont correctes.')
    ajouter('D7',ui.get('sav',{}).get('statut','non_executee'),'docs/validations/navigateur.json')
    valid=ROOT/'docs/validations';valid.mkdir(parents=True,exist_ok=True)
    for p in (CACHE/'experiences').glob('*.json'):
        save(valid/p.name,lire(p))
    if (CACHE/'repl_predefini.json').exists():save(valid/'repl.json',lire(CACHE/'repl_predefini.json'))
    # Les extraits web restent privés ; conserver uniquement les titres/URLs et statuts.
    if web:
        compact={k:({'statut':v.get('statut'),'raison':v.get('raison'),'tentatives':v.get('tentatives')} if isinstance(v,dict) else v) for k,v in web.items() if k!='configuration_services'}
        compact['configuration_services']=web.get('configuration_services')
        for k in ['duckduckgo','tavily']:
            v=web.get(k,{}).get('resultats',[])
            if isinstance(v,dict):v=v.get('results',[])
            compact[k]['liens']=[{'titre':x.get('title'),'url':x.get('url',x.get('href'))} for x in v if isinstance(x,dict)]
        save(valid/'web.json',compact)
    if studio:
        save(valid/'studio_api.json',{'api_locale':studio['api_locale'],'assistants':studio['assistants'],'appels':studio['appels'],
            'reponse':studio['messages'][-1].get('content') if studio.get('messages') else None,'statut_studio_graphique':studio['statut_studio_graphique']})
    if mcp:
        # La recherche web brute reste locale ; le dialogue employé est fictif.
        save(valid/'mcp_python.json',{k:v for k,v in mcp.items() if k!='recherche_reelle'})
    for name,obj in [('n8n',n8n),('inspector',inspector),('navigateur',ui)]:
        if obj:save(valid/f'{name}.json',obj)
    log=(CACHE/'pytest_unit.log').read_text(encoding='utf-8-sig',errors='replace') if (CACHE/'pytest_unit.log').exists() else ''
    passed=re.search(r'(\d+) passed',log)
    r={'statut':'termine_avec_limites' if all(x['statut']!='non_executee' for x in exigences.values()) else 'validation_en_cours',
       'date_utc':datetime.now(timezone.utc).isoformat(),'academique':{'etudiant':'Hachoum Mouad','filiere':'INTELLIGENCE ARTIFICIELLE & SCIENCES DES DONNÉES','annee':'2026-2027','module':'IA Générative Multimodale','enseignant':'Pr. Mohamed Youssfi'},
       'exigences':exigences,'versions':{n:importlib.metadata.version(n) for n in ['langchain','langgraph','langchain-ollama','langchain-mcp-adapters','mcp','langgraph-cli','langgraph-api','streamlit','torch','open-clip-torch','chromadb','ddgs']},
       'modeles_locaux':{**lire(CACHE/'capacites.json',{}),'modele_texte_sav':TEXT_MODEL},'indexation':lire(CACHE/'indexation.json',[]),
       'tests_unitaires':{'reussis':int(passed.group(1)) if passed else None,'type':'sans appel LLM ; fixture de citations simulée explicitement'},
       'sav':{'total':sav.get('total'),'structure_reussie':sav.get('structure_reussie'),'registre_inchange':sav.get('registre_inchange'),'relecture':sav.get('relecture')},
       'comparaison':lire(ROOT/'docs/comparaison_avant_apres.json',{}),
       'videos':lire(CACHE/'acces_videos.json',[]),'limites':['Données et garanties fictives ; date de référence 2026-11-27.',
          'Petits corpus ; les résultats ne mesurent aucune généralisation.',
          'Les citations connues ne garantissent pas leur pertinence sémantique.',
          'Aucune exécution Python libre par un agent ; aucun email réel.',
          'Les statuts bloqués ou non exécutés ne sont pas des succès.']}
    save(ROOT/'resultats_tp5.json',r)
    print('Rapport actualisé :',len(exigences),'exigences,',r['statut'])

if __name__=='__main__':main()
