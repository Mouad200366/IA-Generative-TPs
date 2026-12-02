"""B1 : graphes pédagogiques réellement exécutés, sans données personnelles."""
import operator
from typing import TypedDict,Annotated,Literal

from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from langgraph.graph import StateGraph,MessagesState,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt,Command
from src.core import ROOT,model,trace
from src.outils import calculer


def bases():
    class Etat(TypedDict):
        messages:Annotated[list,add_messages]
        compteur:Annotated[int,operator.add]
    def noeud(s):return {'messages':[AIMessage(content=s['messages'][-1].content.upper()[::-1])],'compteur':1}
    b=StateGraph(Etat);b.add_node('transformer',noeud);b.add_edge(START,'transformer');b.add_edge('transformer',END)
    simple=b.compile()
    r=simple.invoke({'messages':[HumanMessage('bonjour')],'compteur':0})
    class RH(TypedDict,total=False):
        age:int
        salaire:float
        decision:str
    def analyser(s):return {'decision':'standard' if s['age']<=30 and s['salaire']<=40000 else 'validation_forcee'}
    b=StateGraph(RH);b.add_node('analyser',analyser)
    b.add_node('standard',lambda s:{'decision':'standard'});b.add_node('validation_forcee',lambda s:{'decision':'validation_forcee'})
    b.add_edge(START,'analyser');b.add_conditional_edges('analyser',lambda s:s['decision'],{'standard':'standard','validation_forcee':'validation_forcee'})
    b.add_edge('standard',END);b.add_edge('validation_forcee',END);rh=b.compile()
    class Dossier(TypedDict,total=False):
        restants:int
        rappels:int
        statut:str
    def verifier(s):
        if not 0<=s['restants']<=8:raise ValueError('Dossier borné à huit pièces.')
        return {'statut':'incomplet' if s['restants'] else 'complet'}
    b=StateGraph(Dossier);b.add_node('verifier',verifier)
    b.add_node('rappeler',lambda s:{'restants':s['restants']-1,'rappels':s.get('rappels',0)+1})
    b.add_node('valider',lambda s:{'statut':'valide'})
    b.add_edge(START,'verifier');b.add_conditional_edges('verifier',lambda s:'rappeler' if s['statut']=='incomplet' else 'valider',{'rappeler':'rappeler','valider':'valider'})
    b.add_edge('rappeler','verifier');b.add_edge('valider',END);dossier=b.compile()
    for name,g in [('simple',simple),('rh',rh),('dossier',dossier)]:
        p=ROOT/'docs/diagrammes'/f'{name}.mmd';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(g.get_graph().draw_mermaid(),encoding='utf-8')
    return {'simple':{'messages':trace(r['messages']),'compteur':r['compteur']},
        'branches_rh':[rh.invoke({'age':23,'salaire':20000}),rh.invoke({'age':55,'salaire':65000})],
        'dossier':dossier.invoke({'restants':4,'rappels':0},{'recursion_limit':25}),
        'streaming_dossier':list(dossier.stream({'restants':2,'rappels':0},stream_mode='updates'))}


def agent_outils_memoire():
    llm=model(tokens=180).bind_tools([calculer])
    def agent(s):return {'messages':[llm.invoke([SystemMessage(content='Utilise calculer pour chaque calcul demandé. Ne devine aucune information personnelle absente.'),*s['messages']])]}
    b=StateGraph(MessagesState);b.add_node('agent',agent);b.add_node('tools',ToolNode([calculer]))
    b.add_edge(START,'agent');b.add_conditional_edges('agent',lambda s:'tools' if s['messages'][-1].tool_calls else END,{'tools':'tools',END:END});b.add_edge('tools','agent')
    g=b.compile(checkpointer=InMemorySaver());c={'configurable':{'thread_id':'b-memoire'},'recursion_limit':12}
    e=list(g.stream({'messages':[HumanMessage('Mon code fictif est Sable27. Calcule 18 fois 27 avec calculer.')]},c,stream_mode='updates'))
    r=g.invoke({'messages':[HumanMessage('Quel est mon code fictif ?')]},c)
    autre=g.invoke({'messages':[HumanMessage('Quel est mon code fictif ?')]},{'configurable':{'thread_id':'b-autre'},'recursion_limit':10})
    (ROOT/'docs/diagrammes/agent_outils.mmd').write_text(g.get_graph().draw_mermaid(),encoding='utf-8')
    return {'noeuds_stream':[list(x) for x in e],'messages':trace(r['messages']),'thread_independant':trace(autre['messages'])}


def hitl_graphe():
    class Etat(TypedDict,total=False):
        brouillon:str
        approuve:bool
        statut:str
    b=StateGraph(Etat)
    b.add_node('brouillon',lambda s:{'brouillon':'Message fictif : proposition de rendez-vous pédagogique.'})
    def revue(s):
        reponse=interrupt({'brouillon':s['brouillon'],'action':'approve/edit/reject'})
        if reponse['action']=='edit':return {'brouillon':reponse['texte'],'approuve':True}
        return {'approuve':reponse['action']=='approve'}
    b.add_node('revue',revue);b.add_node('terminer',lambda s:{'statut':'en_attente_fictive' if s['approuve'] else 'rejete_sans_envoi'})
    b.add_edge(START,'brouillon');b.add_edge('brouillon','revue');b.add_edge('revue','terminer');b.add_edge('terminer',END)
    g=b.compile(checkpointer=InMemorySaver());preuves=[]
    for action in ['approve','edit','reject']:
        c={'configurable':{'thread_id':'b-hitl-'+action}}
        r=g.invoke({},c);assert r.get('__interrupt__')
        fin=g.invoke(Command(resume={'action':action,'texte':'Brouillon corrigé par la décision simulée.'}),c)
        preuves.append({'decision_simulee':action,'interruption':r['__interrupt__'][0].value,'fin':fin})
    (ROOT/'docs/diagrammes/hitl.mmd').write_text(g.get_graph().draw_mermaid(),encoding='utf-8')
    return {'scenarios':preuves,'envois_reels':0}
