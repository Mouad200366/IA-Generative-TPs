"""Évaluation réelle par cas avec reprise et contrôles structurels distincts de la sémantique."""
import asyncio
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,CACHE,sha,save,MODEL,TEXT_MODEL
from src.sav import construire_sav
from src.mcp_client import outils_distants

DEPENDANCES=['src/sav.py','src/documentaire.py','src/fidelite.py','src/rag/retrieval.py','src/outils.py','src/mcp_client.py','mcp_rag_server.py','data/registres/provenance.json']
CODE_EXECUTE={d:sha(ROOT/d) for d in DEPENDANCES}

def signature(cas):
    return hashlib.sha256(json.dumps({'cas':cas,'modele':MODEL,'modele_texte':TEXT_MODEL,'code':CODE_EXECUTE},sort_keys=True).encode()).hexdigest()

async def main(selection=None):
    for tentative in range(30):
        try:
            await outils_distants('rag')
            break
        except Exception:
            if tentative==29:raise RuntimeError('Serveur RAG non prêt : évaluation non commencée.')
            await asyncio.sleep(1)
    cas=json.loads((ROOT/'tests/cas_sav.json').read_text(encoding='utf-8'))
    registre=ROOT/'data/registres/garanties.json';initial=sha(registre)
    resultats=[]
    for c in cas:
        p=CACHE/'evaluation_sav'/f'{c["id"]}.json';sig=signature(c)
        ancien=json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
        if selection is not None and c['id'] not in selection:
            if ancien is None:raise ValueError('Aucune preuve antérieure pour '+c['id'])
            resultats.append({**ancien,'reutilisation':'Scénario non concerné par les changements ; preuve antérieure conservée, pas de nouvelle exécution.'})
            print('Non concerné, conservé',c['id'],flush=True);continue
        if ancien and ancien.get('signature')==sig:
            resultats.append(ancien);print('Réutilisé',c['id'],flush=True);continue
        print('DÉBUT',c['id'],flush=True);debut=time.perf_counter();url=os.environ.get('TP5_MCP_RAG_URL')
        try:
            if c.get('mcp_indisponible'):os.environ['TP5_MCP_RAG_URL']='http://127.0.0.1:24999/mcp'
            r=await construire_sav().ainvoke({'question':c['question'],'image_ref':c.get('image_ref'),'traces':[],'visites':0},{'recursion_limit':8})
            controles={'categorie':r.get('categorie')==c['categorie'],'agent':r.get('agent_selectionne')==c['agent'],
                'terminaison':r.get('visites',0)<=2 and bool(r.get('reponse_finale')),
                'routage_exclusif':len({t['agent'] for t in r.get('traces',[]) if 'agent' in t})<=1,
                'registre_inchange':sha(registre)==initial}
            if 'statut' in c:controles['statut']=r.get('statut')==c['statut']
            if c.get('agent')=='agent_documentaire' and 'attendu_semantique' in c:
                controles['citations_presentes']=bool(r.get('sources'))
                services=[t['resultat_service'] for t in r.get('traces',[]) if 'resultat_service' in t]
                controles['references_connues']=bool(services) and not any(s.get('references_inconnues') for s in services)
                if c.get('image_ref'):controles['pixels_transmis']=any(s.get('images_transmises_au_modele',0)>0 for s in services)
            item={'id':c['id'],'signature':sig,'cas':c,'execution_reelle':True,'resultat':r,'controles_structurels':controles,
                  'tous_controles_structurels':all(controles.values()),'evaluation_semantique':'a_relire' if 'attendu_semantique' in c else 'non_applicable',
                  'secondes':time.perf_counter()-debut}
        except Exception as exc:
            item={'id':c['id'],'signature':sig,'cas':c,'execution_reelle':True,'erreur':type(exc).__name__,
                  'tous_controles_structurels':False,'secondes':time.perf_counter()-debut}
        finally:
            if url is None:os.environ.pop('TP5_MCP_RAG_URL',None)
            else:os.environ['TP5_MCP_RAG_URL']=url
        save(p,item);resultats.append(item)
        save(CACHE/'evaluation_sav_resume.json',{'cas_executes':len(resultats),'controles_structurels_reussis':sum(x['tous_controles_structurels'] for x in resultats),'total':len(cas)})
        print('FIN',c['id'],item['tous_controles_structurels'],round(item['secondes'],1),'s',flush=True)
        with (ROOT/'PROGRESS.md').open('a',encoding='utf-8') as f:f.write(f'\n- Cas SAV {c["id"]} exécuté : contrôles structurels={item["tous_controles_structurels"]}.\n')
    save(ROOT/'docs/evaluation_sav.json',{'cas':resultats,'total':len(resultats),'structure_reussie':sum(x['tous_controles_structurels'] for x in resultats),'registre_inchange':sha(registre)==initial})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cas',nargs='+');args=p.parse_args()
    asyncio.run(main(set(args.cas) if args.cas else None))
