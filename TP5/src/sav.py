"""D : orchestrateur exclusif et deux agents spécialisés, documentation via MCP réel."""
import json
from typing import Annotated,Literal,TypedDict
from pydantic import BaseModel,ConfigDict,Field
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage
from langgraph.graph import StateGraph,START,END
import operator
import re

from src.core import model,trace,TEXT_MODEL
from src.mcp_client import outils_distants
from src.outils import consulter_garantie


class Classification(BaseModel):
    model_config=ConfigDict(extra='forbid')
    categories:list[Literal['documentation','garantie']]=Field(max_length=2)


class EtatSAV(TypedDict,total=False):
    question:str
    image_ref:str|None
    categorie:str|None
    agent_selectionne:str|None
    reponse_finale:str
    sources:list
    statut:str
    traces:Annotated[list,operator.add]
    visites:int
    numero_serie:str|None


def decoder_mcp(message):
    artifact=getattr(message,'artifact',None)
    if isinstance(artifact,dict):
        for key in ['structured_content','structuredContent']:
            if isinstance(artifact.get(key),dict):return artifact[key]
    content=message.content
    if isinstance(content,list):
        content='\n'.join(x.get('text','') for x in content if isinstance(x,dict))
    if isinstance(content,str):return json.loads(content)
    if isinstance(content,dict):return content
    raise ValueError('Réponse MCP non structurée.')


def presenter_garantie(resultat):
    """Aucun fait contractuel généré : présentation du seul retour de l'outil."""
    statut=resultat['statut'];numero=resultat.get('numero_serie','')
    entetes={
        'numero_manquant':'Numéro de série manquant : précisez-le pour consulter le registre.',
        'numero_invalide':f'Le numéro {numero} est syntaxiquement invalide. Ce contrôle de format ne permet pas de conclure à l\'existence ou à l\'absence d\'une garantie.',
        'inconnu':f'Le numéro {numero} est absent du registre fictif consulté ; aucune conclusion sur un autre registre.',
        'valide':f'La garantie du numéro {numero} est valide à la date de référence.',
        'expiree':f'La garantie du numéro {numero} est expirée à la date de référence.',
        'non_commencee':f'La garantie du numéro {numero} n\'a pas encore commencé à la date de référence.'}
    lignes=[entetes.get(statut,'Statut de garantie non interprétable.')]
    for cle,libelle in [('produit','Produit'),('debut','Début'),('fin','Fin'),('conditions','Conditions')]:
        if cle in resultat:lignes.append(f'{libelle} : {resultat[cle]}')
    lignes.append('Date de référence : '+resultat['date_reference']+'. Données entièrement fictives.')
    return '\n\n'.join(lignes)


async def agent_documentaire(state):
    try:
        tools=await outils_distants('rag')
        if {t.name for t in tools}!={'rag_multimodal'}:raise ValueError('Outil distant inattendu.')
        a=create_agent(model(tokens=300),tools,
            system_prompt='Agent documentaire. Appelle obligatoirement rag_multimodal une seule fois avec la question complète et image_ref reçue. N\'invente aucune référence d\'image. Après le résultat, restitue brièvement les données du service sans ajouter de fait.',
            middleware=[ModelCallLimitMiddleware(run_limit=3)])
        message=json.dumps({'question':state['question'],'image_ref':state.get('image_ref')},ensure_ascii=False)
        r=await a.ainvoke({'messages':[HumanMessage(content=message)]},{'recursion_limit':10})
        retours=[m for m in r['messages'] if isinstance(m,ToolMessage) and m.name=='rag_multimodal']
        if len(retours)!=1:raise ValueError('Un unique appel distant est requis.')
        result=decoder_mcp(retours[0])
        if 'texte' not in result:raise ValueError('Le service n\'a pas retourné de réponse documentaire.')
        # Préserver le texte sourcé du service plutôt qu'une nouvelle paraphrase non vérifiée.
        return {'reponse_finale':result['texte'],'sources':result.get('sources',[]),'statut':result.get('statut','erreur_service'),
            'traces':[{'agent':'agent_documentaire','transport':'streamable_http','messages':trace(r['messages']),
                       'resultat_service':result,'restitution':'texte sourcé du service conservé à l\'identique'}]}
    except Exception as exc:
        return {'reponse_finale':'Le service documentaire est indisponible ou la demande a été refusée. Vérifiez le service et la référence d\'image.',
                'sources':[],'statut':'erreur_mcp','traces':[{'agent':'agent_documentaire','erreur':type(exc).__name__}]}


async def agent_garantie(state):
    from langchain.agents.middleware import wrap_tool_call
    @wrap_tool_call
    async def verifier_numero(request,handler):
        if request.tool_call['args'].get('numero_serie')!=state['numero_serie']:
            return ToolMessage(content='Numéro modifié par le modèle : appel refusé. Recopie exactement le numéro fourni : '+state['numero_serie'],
                tool_call_id=request.tool_call['id'],name=request.tool_call['name'])
        return await handler(request)
    a=create_agent(model(TEXT_MODEL,tokens=260),[consulter_garantie],
        system_prompt='Agent garantie d\'un SAV fictif. Utilise exclusivement consulter_garantie une fois pour connaître les données de garantie. Recopie le numéro reçu, n\'invente pas de registre, dates ou conditions. Indique la date de référence. Si inconnu, invalide ou manquant, signale-le. Réponds en français.',
        middleware=[verifier_numero,ModelCallLimitMiddleware(run_limit=4)])
    r=await a.ainvoke({'messages':[HumanMessage(content=json.dumps({'question':state['question'],'numero_serie':state.get('numero_serie')},ensure_ascii=False))]},
                     {'recursion_limit':10})
    retours=[]
    for m in r['messages']:
        if isinstance(m,ToolMessage) and m.name=='consulter_garantie':
            try:
                valeur=decoder_mcp(m)
                if valeur.get('numero_serie')==state['numero_serie']:retours.append(m)
            except (ValueError,TypeError):pass
    if len(retours)!=1:
        return {'reponse_finale':'La garantie n\'a pas pu être vérifiée avec un unique appel au registre.',
                'sources':[],'statut':'outil_non_valide','traces':[{'agent':'agent_garantie','messages':trace(r['messages'])}]}
    resultat=decoder_mcp(retours[0])
    return {'reponse_finale':presenter_garantie(resultat),'sources':[],'statut':resultat['statut'],
            'traces':[{'agent':'agent_garantie','outil_local':'consulter_garantie','registre':resultat,'messages':trace(r['messages']),
                       'restitution':'Présentation déterministe du résultat structuré ; la paraphrase LLM reste dans la trace.'}]}


def extraire_numero(question):
    # Exiger au moins un chiffre dans le token évite de prendre « est-elle » pour un numéro.
    numeros=list(dict.fromkeys(re.findall(r'\b(?=[A-Z0-9-]*[0-9])[A-Z][A-Z0-9]{1,12}-[A-Z0-9]{4}\b',question.upper())))
    return numeros[0] if len(numeros)==1 else None


def construire_sav():
    classif=model(TEXT_MODEL,tokens=100).with_structured_output(Classification,method='json_schema')
    async def orchestrateur(state):
        if state.get('reponse_finale'):
            return {'visites':state.get('visites',0)+1,'traces':[{'noeud':'orchestrateur','action':'terminaison'}]}
        if state.get('visites',0):
            return {'reponse_finale':'La demande n\'a pas abouti. Précisez votre question.', 'statut':'erreur_bornee'}
        try:
            d=await classif.ainvoke([SystemMessage(content='Analyse les ACTIONS explicitement demandées, pas les objets ou mots de contexte. Catégories autorisées : documentation = demander une explication technique, une procédure, une notice, le sens d\'un code ou d\'un pictogramme ; garantie = demander si un appareil est couvert contractuellement, ou consulter les dates/conditions de sa garantie. La présence d\'un appareil, d\'une panne ou d\'un numéro de série dans une question de garantie NE constitue PAS une demande documentaire. Inclure les deux catégories seulement si l\'utilisateur demande effectivement les DEUX actions. Une seule action claire donne une liste avec UN SEUL élément ; deux actions explicites donnent deux éléments ; aucune action identifiable donne une liste vide. Une garantie reste garantie même si le numéro manque. Données volontairement fictives. Ne réponds pas au fond, retourne uniquement les catégories.'),
                HumanMessage(content=json.dumps({'question':state['question'],'image_ref':state.get('image_ref')},ensure_ascii=False))])
        except Exception as exc:
            return {'categorie':None,'agent_selectionne':None,'reponse_finale':'Précisez si la demande concerne le manuel ou une garantie.',
                    'sources':[],'statut':'classification_invalide','visites':1,'traces':[{'noeud':'orchestrateur','erreur':type(exc).__name__}]}
        categories=list(dict.fromkeys(d.categories));categorie=categories[0] if len(categories)==1 else None
        numero=extraire_numero(state['question'])
        base={'categorie':categorie,'numero_serie':numero,'visites':1,
              'traces':[{'noeud':'orchestrateur','modele':TEXT_MODEL,'classification_structuree':d.model_dump()}]}
        if categorie is None or (categorie=='garantie' and numero is None):
            precision='Indiquez un unique numéro de série pour vérifier la garantie fictive.' if categorie=='garantie' else 'Précisez une seule demande : documentation technique ou vérification de garantie.'
            return {**base,'agent_selectionne':None,'reponse_finale':precision,
                    'sources':[],'statut':'precision_requise'}
        return {**base,'agent_selectionne':'agent_'+('documentaire' if categorie=='documentation' else 'garantie')}
    def router(state):
        if state.get('reponse_finale'):return END
        return state['agent_selectionne']
    b=StateGraph(EtatSAV);b.add_node('orchestrateur',orchestrateur)
    b.add_node('agent_documentaire',agent_documentaire);b.add_node('agent_garantie',agent_garantie)
    b.add_edge(START,'orchestrateur');b.add_conditional_edges('orchestrateur',router,{'agent_documentaire':'agent_documentaire','agent_garantie':'agent_garantie',END:END})
    b.add_edge('agent_documentaire','orchestrateur');b.add_edge('agent_garantie','orchestrateur')
    return b.compile()
