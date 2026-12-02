"""Démonstrations A : appels réels, middlewares et HITL sans effet externe."""
from typing import TypedDict,Literal
from pydantic import BaseModel,Field
from langchain.agents import create_agent
from langchain.agents.middleware import (wrap_model_call,dynamic_prompt,wrap_tool_call,
    before_agent,after_agent,PIIMiddleware,HumanInTheLoopMiddleware,AgentMiddleware,ModelCallLimitMiddleware)
from langchain_core.messages import HumanMessage,AIMessage,ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.core import model,MODEL,SECOND_MODEL,trace
from src.outils import calculer,get_employee_infos


def simple_memoire_outils():
    llm=model(tokens=180)
    agent=create_agent(llm,tools=[],system_prompt='Assistant pédagogique concis. Utilise seulement la conversation pour une information personnelle ; sinon dis que tu ne la connais pas.',
                       checkpointer=InMemorySaver())
    simple=agent.invoke({'messages':[HumanMessage('Explique en une phrase à quoi sert un outil pour un agent.')]},
                        {'configurable':{'thread_id':'simple'}})
    c={'configurable':{'thread_id':'memoire-a'}}
    premier=agent.invoke({'messages':[HumanMessage('Mon pseudonyme de séance est Nacre42. Retiens-le pour cette conversation.')]},c)
    suivi=agent.invoke({'messages':[HumanMessage('Quel est mon pseudonyme de séance ?')]},c)
    autre=agent.invoke({'messages':[HumanMessage('Quel est mon pseudonyme de séance ?')]},
                       {'configurable':{'thread_id':'memoire-b'}})
    outils=create_agent(llm,[calculer,get_employee_infos],system_prompt='Utilise obligatoirement les outils pour les calculs et les données simulées des employés. Réponds brièvement.')
    out=outils.invoke({'messages':[HumanMessage('Calcule 18 fois 27 et donne le salaire fictif de EmployeDemo.')]},
                      {'recursion_limit':12})
    return {'simple':trace(simple['messages']),'memoire_premier':trace(premier['messages']),
        'suivi':trace(suivi['messages']),'second_thread':trace(autre['messages']),
        'memoire_retrouvee':'Nacre42' in suivi['messages'][-1].content,
        'threads_isoles':'Nacre42' not in autre['messages'][-1].content,
        'outils':trace(out['messages'])}


class Contexte(TypedDict,total=False):
    role:Literal['debutant','expert']
    complexite:Literal['simple','avancee']


def middlewares():
    selections=[];prompts=[];hooks=[]
    premier=model(tokens=180);second=model(SECOND_MODEL,tokens=180)
    @wrap_model_call
    def route(request,handler):
        avance=(request.runtime.context or {}).get('complexite')=='avancee'
        selections.append(MODEL if avance else SECOND_MODEL)
        return handler(request.override(model=premier if avance else second))
    @dynamic_prompt
    def prompt(request):
        expert=(request.runtime.context or {}).get('role')=='expert'
        s='Assistant pédagogique. '+('Donne une explication technique concise avec le terme attention causale.' if expert else 'Explique simplement en deux phrases sans jargon.')
        prompts.append(s);return s
    class Hooks(AgentMiddleware):
        def before_agent(self,state,runtime):hooks.append('before_agent')
        def before_model(self,state,runtime):hooks.append('before_model')
        def after_model(self,state,runtime):hooks.append('after_model')
        def after_agent(self,state,runtime):hooks.append('after_agent')
    a=create_agent(second,tools=[],middleware=[route,prompt,Hooks()],context_schema=Contexte)
    r1=a.invoke({'messages':[HumanMessage('Explique un agent conversationnel.')]},context={'complexite':'simple','role':'debutant'})
    r2=a.invoke({'messages':[HumanMessage('Explique un agent conversationnel.')]},context={'complexite':'avancee','role':'expert'})
    @wrap_tool_call
    def erreurs(request,handler):
        try:return handler(request)
        except Exception as exc:
            return ToolMessage(content='Erreur contrôlée : '+type(exc).__name__+'. Corriger les paramètres sans réessayer en boucle.',
                               tool_call_id=request.tool_call['id'],name=request.tool_call['name'])
    e=create_agent(premier,[calculer],middleware=[erreurs,ModelCallLimitMiddleware(run_limit=3)],
        system_prompt='Appelle une seule fois le calculateur pour l\'opération demandée, même si elle est impossible ; rapporte ensuite l\'erreur de l\'outil sans la cacher.')
    er=e.invoke({'messages':[HumanMessage('Utilise calculer pour la division de 5 par 0.')]},{'recursion_limit':10})
    return {'modeles_selectionnes':selections,'prompts_effectifs':prompts,'hooks_observes':hooks,
            'debutant':trace(r1['messages']),'expert':trace(r2['messages']),'erreur_reelle':trace(er['messages'])}


def garde_fous():
    @before_agent(can_jump_to=['end'])
    def filtrer(state,runtime):
        if any('CONTENU_INTERDIT_DEMO' in str(m.content) for m in state['messages'] if m.type=='human'):
            return {'messages':[AIMessage(content='Requête bloquée par la règle pédagogique déterministe.')],'jump_to':'end'}
    class Reponse(BaseModel):
        texte:str=Field(min_length=1,max_length=800)
    validations=[]
    @after_agent
    def valider(state,runtime):
        Reponse(texte=state['messages'][-1].content);validations.append(True)
    a=create_agent(model(tokens=180),tools=[],middleware=[filtrer,PIIMiddleware('email',strategy='redact',apply_to_input=True,apply_to_output=True),valider])
    bloc=a.invoke({'messages':[HumanMessage('CONTENU_INTERDIT_DEMO')]})
    pii=a.invoke({'messages':[HumanMessage('Résume ce contact fictif sans réafficher son adresse : client@example.invalid.')]})
    # Une sortie invalide est réellement rejetée par le même schéma de validation.
    invalide=False
    try:Reponse(texte='')
    except ValueError:invalide=True
    return {'filtrage':trace(bloc['messages']),'pii':trace(pii['messages']),
            'validations_sortie':validations,'schema_rejette_sortie_vide':invalide}


def hitl():
    effets=[]
    @tool
    def preparer_email_fictif(destinataire:str,objet:str)->dict:
        """Met un email SIMULÉ en attente dans cette démonstration, sans transmission réseau ni envoi réel."""
        effets.append({'destinataire':destinataire,'objet':objet})
        return {'statut':'en_attente_fictive','aucun_envoi':True}
    a=create_agent(model(tokens=180),[preparer_email_fictif],
        system_prompt='Utilise preparer_email_fictif une seule fois pour la demande. Après une décision humaine, respecte-la et ne redemande pas le même appel.',
        middleware=[HumanInTheLoopMiddleware(interrupt_on={'preparer_email_fictif':{'allowed_decisions':['approve','edit','reject']}})],
        checkpointer=InMemorySaver())
    preuves=[]
    for action in ['approve','edit','reject']:
        c={'configurable':{'thread_id':'hitl-'+action}}
        pause=a.invoke({'messages':[HumanMessage('Prépare un email fictif à client@example.invalid, objet Démonstration TP5. Aucun envoi réel.')]},c)
        assert pause.get('__interrupt__'),'Interruption HITL attendue'
        avant=len(effets)
        decision={'type':action}
        if action=='edit':decision['edited_action']={'name':'preparer_email_fictif','args':{'destinataire':'revision@example.invalid','objet':'Objet corrigé par le scénario de test'}}
        if action=='reject':decision['message']='Rejet du scénario de test ; ne pas préparer cet email.'
        fin=a.invoke(Command(resume={'decisions':[decision]}),c)
        preuves.append({'decision_test_simulee':action,'interruption':pause['__interrupt__'][0].value,
            'reprise':trace(fin['messages']),'effets_locaux_nouveaux':len(effets)-avant})
    return {'scenarios':preuves,'emails_simules':effets,'envois_reels':0,
            'note':'Décisions humaines simulées par le test ; interruptions et reprises LangGraph réelles.'}


def creer_agent_rag():
    from src.documentaire import rechercher_documents,PROMPT
    from src.fidelite import verifier_reponse
    from langchain.agents import AgentState
    class EtatDocumentaire(AgentState):
        controle_documentaire:dict
        brouillon_documentaire:str
    class AncrageDocumentaire(AgentMiddleware):
        state_schema=EtatDocumentaire
        def after_agent(self,state,runtime):
            dernier=state['messages'][-1]
            texte,controle=verifier_reponse(state['messages'])
            return {'messages':[dernier.model_copy(update={'content':texte})],
                    'brouillon_documentaire':dernier.content,'controle_documentaire':controle}
    return create_agent(model(),[rechercher_documents],system_prompt=PROMPT,
        checkpointer=InMemorySaver(),middleware=[ModelCallLimitMiddleware(run_limit=5),AncrageDocumentaire()])
