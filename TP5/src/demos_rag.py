"""Comparaison pédagogique A6/B2 sur un seul corpus et un seul index."""
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from src.core import trace
from src.demos_langchain import creer_agent_rag
from src.documentaire import construire_graphe,normaliser_resultat,rechercher

QUESTIONS=['Que signifie le code E17 de la PX-200 ?',
           'Quelle action dois-je effectuer pour résoudre ce problème ?',
           'Selon les manuels, quelle est la capitale de la Norvège ?']

def langchain_rag():
    a=creer_agent_rag();c={'configurable':{'thread_id':'a6-demo'},'recursion_limit':14};r=[]
    for q in QUESTIONS:
        s=a.invoke({'messages':[HumanMessage(content=q)]},c)
        r.append({'question':q,'texte':s['messages'][-1].content,'messages':trace(s['messages']),
                  'controle_documentaire':s.get('controle_documentaire'),'brouillon_documentaire':s.get('brouillon_documentaire')})
    return {'architecture':'create_agent + retriever outil + InMemorySaver','questions':r}

def langgraph_rag():
    g=construire_graphe(InMemorySaver());c={'configurable':{'thread_id':'b2-demo'},'recursion_limit':14};r=[]
    for q in QUESTIONS:
        s=g.invoke({'messages':[HumanMessage(content=q)],'appels':0,'image_ref':None,'relectures':0,'images_transmises':0},c)
        r.append({'question':q,**normaliser_resultat(s)})
    return {'architecture':'StateGraph explicite + ToolNode + InMemorySaver','questions':r}

def modes_recherche():
    modes=[('texte_texte','Que signifie le code E17 de la PX-200 ?',None,'texte'),
           ('texte_image','Voyant orange et pictogramme feuille barrée',None,'image'),
           ('image_texte','', 'img_px200_01','texte'),
           ('image_image','', 'img_px200_01','image'),
           ('hybride','Quelle procédure pour ce voyant ?', 'img_px200_01','tous')]
    r=[]
    for nom,q,im,modalite in modes:
        result=rechercher(q,im,modalite,k=4)
        r.append({'mode':nom,'texte':q,'image_ref':im,'sources':result['sources'],'execution_reelle':True})
    return {'modes':r,'limite':'Les images de requête identiques aux figures du corpus constituent des contrôles de cohérence, pas un test de généralisation visuelle.'}
