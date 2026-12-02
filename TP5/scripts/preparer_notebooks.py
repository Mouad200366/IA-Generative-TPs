"""Quatre notebooks pédagogiques ; seules des preuves d'exécution réelles sont affichées."""
import ast
import textwrap
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
ACA='''**Hachoum Mouad** · INTELLIGENCE ARTIFICIELLE & SCIENCES DES DONNÉES

2026-2027 · IA Générative Multimodale · **Pr. Mohamed Youssfi**

Les démonstrations adaptent les deux notebooks officiels du professeur, avec modèles
Ollama locaux et ressources originales fictives. Aucun support original ni clé n'est
reproduit. Les cellules sont exécutées depuis un noyau neuf. Pour éviter les appels
redondants, les preuves réelles déjà sauvegardées sont réutilisées à configuration
identique ; un rechargement n'est pas présenté comme un nouvel appel au modèle.
Les scripts de test permettent de relancer explicitement une intégration.
'''
SETUP='''
import inspect, json, sys
from pathlib import Path
from IPython.display import Code, SVG, display
from src.core import ROOT, CACHE, experiment
assert Path(sys.prefix).resolve() == (ROOT/'.venv').resolve()
def lire(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def montrer(obj): print(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
def preuve(nom): return lire(ROOT/'docs/validations'/f'{nom}.json')
rapport=lire(ROOT/'resultats_tp5.json')
montrer(rapport['versions'])
'''

def notebook(nom,titre,sections):
    cells=[nbf.v4.new_markdown_cell('# '+titre+'\n\n'+ACA),nbf.v4.new_code_cell(textwrap.dedent(SETUP).strip())]
    for type_,s in sections:
        s=textwrap.dedent(s).strip()
        if type_=='code':ast.parse(s)
        cells.append(nbf.v4.new_code_cell(s) if type_=='code' else nbf.v4.new_markdown_cell(s))
    cells.append(nbf.v4.new_markdown_cell('## Sources et limites\n\nAdaptations : Pr. Mohamed Youssfi, `agentic_ai_with_langchain_V3.ipynb` et `demo-langgraph.ipynb`. Références détaillées dans [SOURCES.md](SOURCES.md). Les traces montrent les appels et résultats observables, sans solliciter de raisonnement privé. Les statuts bloqués, partiels ou non exécutés restent distincts des validations.'))
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3.11 — TP5 UV','language':'python'},'language_info':{'name':'python','version':'3.11'}})
    nbf.validate(nb);(ROOT/nom).write_text(nbf.writes(nb),encoding='utf-8',newline='\n')

def main():
    notebook('TP5_A_LangChain.ipynb','TP5 A — LangChain : agents, outils et mémoire',[
      ('md','''## A1–A3. Agent simple, mémoire et outils

Le **MIND** est le modèle qui décide d'une réponse ou d'un appel ; le **BODY** regroupe
les outils qui agissent sur des données. Le cycle **ReAct** alterne décision, action
et observation. Les journaux ci-dessous exposent uniquement les messages publics et
les appels d'outils, pas le raisonnement privé du modèle.

`create_agent` gère la boucle d'exécution. `InMemorySaver` conserve les messages par
`thread_id` : les deux conversations ne doivent pas partager le pseudonyme fictif.
Une base vectorielle conserve au contraire des représentations de documents ; elle
ne remplace pas cette mémoire conversationnelle. Les salaires et anciennetés sont
des valeurs simulées, jamais des données réelles d'employés.'''),
      ('code','''from src.demos_langchain import simple_memoire_outils
display(Code(inspect.getsource(simple_memoire_outils),language='python'))
r=experiment('a1_a3',simple_memoire_outils,['src/outils.py'])
montrer(r['resultat'])'''),
      ('md','''## A4. Outils prédéfinis

DuckDuckGo/DDGS et Tavily ont des tests séparés. Les résultats bruts sont locaux ;
les titres et URL publiés ne remplacent pas une recherche inaccessible. Une clé
Tavily absente reste un blocage, sans réponse simulée.

Le REPL n'est pas une sandbox OS garantie. Seuls deux programmes mathématiques
prédéfinis sont exécutés dans un sous-processus `-I`, sans clés, dans un répertoire
temporaire et avec délai maximal. Aucune exécution libre générée par l'agent n'est
validée et cet outil n'est pas exposé dans Streamlit.'''),
      ('code',"montrer(preuve('web')); montrer(preuve('repl'))"),
      ('md','''## A5. Middlewares

Le middleware de modèle sélectionne réellement Llama 3.2 1B ou Qwen3-VL selon le
contexte d'exécution. Le prompt change pour les rôles débutant/expert. L'erreur
de division par zéro est interceptée dans un `ToolMessage`. Les hooks observés
sont before_agent, before_model, after_model et after_agent.

Le filtrage déterministe, `PIIMiddleware` et la validation de sortie sont complémentaires
et ne constituent pas une garantie universelle. Le HITL interrompt un outil fictif,
puis reprend avec `Command` et un checkpointer. Les décisions approve/edit/reject
sont simulées par le scénario reproductible ; aucun email n'est envoyé.'''),
      ('code','''from src.demos_langchain import middlewares,garde_fous,hitl
for nom,fonction in [('a5_middlewares',middlewares),('a5_guardrails',garde_fous),('a5_hitl',hitl)]:
    display(Code(inspect.getsource(fonction),language='python'))
    montrer(experiment(nom,fonction)['resultat'])'''),
      ('md','''## A6. RAG comme outil

Les mêmes manuels fictifs servent aux parties A, B et D. PyMuPDF extrait les pages
et figures ; OpenCLIP ViT-B-32 produit des vecteurs normalisés de dimension 512,
stockés dans ChromaDB avec distance cosinus. Le retriever devient un outil typé.
Les identifiants de preuves restent liés au document et à la page. Une référence
existante ne prouve pas que le passage justifie l'affirmation : les réponses et
leurs éventuelles généralisations abusives sont conservées pour relecture.
La recherche lexicale porte sur tous les fragments existants et complète CLIP :
les identifiants exacts les plus discriminants priment. Les phrases d'un code
identifié sont restituées sans diagnostic paraphrasé. Aucune réponse métier n'est
codée en dur. Les références et extraits sont contrôlés avant restitution.'''),
      ('code','''from src.demos_rag import langchain_rag
display(Code(inspect.getsource(langchain_rag),language='python'))
r=experiment('a6_rag',langchain_rag,['src/documentaire.py','src/rag/retrieval.py','src/rag/embeddings.py'])
montrer(r['resultat'])
montrer(lire(ROOT/'docs/relecture_rag.json'))'''),
      ('code',"montrer({k:v for k,v in rapport['exigences'].items() if k.startswith('A')})")])
    notebook('TP5_B_LangGraph.ipynb','TP5 B — LangGraph : état, routage et RAG explicite',[
      ('md','''## B1. État, nœuds, arêtes et reducers

`TypedDict` décrit les champs ; `MessagesState` utilise `add_messages`. Un reducer
définit comment combiner une mise à jour avec l'état existant. START et END bornent
le graphe compilé. Les exemples RH testent les deux branches imposées (âge ≤30 et
salaire ≤40 000 pour le chemin standard). Le dossier administratif retire une pièce
par rappel et termine ; l'entrée est bornée à huit pièces et la récursion est limitée.
Les diagrammes sont produits localement, sans service de rendu externe.'''),
      ('code','''from src.demos_langgraph import bases,agent_outils_memoire,hitl_graphe
montrer(experiment('b1_bases',bases)['resultat'])
for nom in ['simple','rh','dossier']:display(SVG(filename=str(ROOT/'docs/diagrammes'/f'{nom}.svg')))
'''),
      ('md','''### Agent, ToolNode, mémoire et streaming

L'agent appelle le modèle lié à l'outil de calcul. L'arête conditionnelle passe
par ToolNode lorsque le message contient des appels, puis revient à l'agent.
Les événements affichés sont des mises à jour d'état. La mémoire est séparée par
conversation. Le graphe HITL utilise `interrupt` et `Command` ; toutes les actions
d'email restent fictives.'''),
      ('code','''montrer(experiment('b1_agent',agent_outils_memoire,['src/outils.py'])['resultat'])
montrer(experiment('b1_hitl',hitl_graphe)['resultat'])
for nom in ['agent_outils','hitl']:display(SVG(filename=str(ROOT/'docs/diagrammes'/f'{nom}.svg')))'''),
      ('md','''## B2. Chatbot Agentic RAG explicite

Chemin principal : START → agent → tools → agent → END. Les recherches complémentaires
sont limitées à trois appels. Un nœud final d'ancrage vérifie les extraits et les
références, avec incertitude si nécessaire. Le même backend et la même base que
la partie A sont réutilisés. Les pixels sont transmis après récupération des preuves
pour éviter un diagnostic visuel sans manuel. Les codes alphanumériques exacts peuvent
reclasser les résultats sans remplacer leurs cosinus CLIP ni recalculer leurs vecteurs.'''),
      ('code','''from src.demos_rag import langgraph_rag
display(SVG(filename=str(ROOT/'docs/diagrammes/rag.svg')))
montrer(experiment('b2_rag',langgraph_rag,['src/documentaire.py','src/rag/retrieval.py','src/rag/embeddings.py'])['resultat'])
montrer(lire(ROOT/'docs/relecture_rag.json'))'''),
      ('md','''## B3–B4. API locale, Studio et Streamlit

`langgraph.json` référence `studio_graph.py:graph`. L'API locale et son invocation
sont testées séparément du parcours graphique Studio. La présence d'un serveur ou
d'une clé ne suffit pas à déclarer Studio validé. Streamlit réutilise le même graphe,
avec historique, sessions, citations, passages et appels d'outils.

Lancer `langgraph dev --host 127.0.0.1 --no-browser --allow-blocking`, puis ouvrir
Studio à l'adresse indiquée par le serveur. Pour l'interface :
`uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8505`.
Les statuts ci-dessous sont ceux des vérifications réellement réalisées.'''),
      ('code',"montrer(preuve('studio_api')); montrer(preuve('navigateur')); montrer({k:v for k,v in rapport['exigences'].items() if k.startswith('B')})")])
    notebook('TP5_C_MCP.ipynb','TP5 C — MCP Streamable HTTP et agent n8n',[
      ('md','''## C1. Serveur à deux outils

Le serveur adapté de `mohamedYoussfi/mcp-demo` écoute uniquement sur localhost,
port 24000, endpoint `/mcp`, transport Streamable HTTP. Il expose exactement
`get_employee_infos(name)` (données fictives) et `search(query)` (Tavily réel).
Les paramètres sont validés et les clients ont des délais d'attente.
Un second serveur RAG indépendant est réservé à la partie D.'''),
      ('code',"display(Code(filename=str(ROOT/'mcp_demo_server.py'),language='python'))"),
      ('md','''## C2. Inspector

Le moteur CLI officiel teste initialisation, découverte et appels. La version Node
système 24.11.1 provoquait une erreur libuv à la fermeture malgré un résultat reçu.
Une version portable officielle 24.22.3, vérifiée par SHA-256 et limitée au cache TP5,
résout ce défaut. Ce test CLI ne revendique pas une validation graphique de l'Inspector.'''),
      ('code',"montrer(preuve('inspector'))"),
      ('md','''## C3. Agent Python et outils distants

`MultiServerMCPClient` utilise explicitement `streamable_http`. Les outils sont
découverts à distance puis liés à un véritable agent. Aucune fonction employé
locale ne remplace le service distant. Les reçus serveur hachent les arguments
pour confirmer les appels sans journaliser de données sensibles.'''),
      ('code',"montrer(preuve('mcp_python')); montrer(preuve('web')); montrer(preuve('inspector_search')); montrer(preuve('mcp_search_agent'))"),
      ('md','''## C4. Workflow n8n réel

Le workflow exporté contient un déclencheur manuel adapté, un AI Agent, un Ollama
Chat Model et un MCP Client Tool 1.4 avec `serverTransport=httpStreamable`.
Il est importé et exécuté dans l'instance locale TP5. L'export ne contient aucune
clé ; la configuration Ollama et la base n8n restent locales. Le parcours CLI est
distingué du parcours graphique. Une absence de clé Tavily reste explicitement bloquée.

Préparer avec `scripts/preparer_n8n.py`, importer par
`scripts/n8n_local.ps1 -Action prepare`, puis tester `-Action employee` ou `-Action web`.
Le lanceur fixe le stockage local, la boucle réseau locale et les options de télémétrie.'''),
      ('code',"montrer(lire(ROOT/'n8n/workflow_mcp_agent.json')); montrer(preuve('n8n')); montrer(preuve('n8n_search'))"),
      ('code',"montrer({k:v for k,v in rapport['exigences'].items() if k.startswith('C')})")])
    notebook('TP5_D_Systeme_Multi_Agents.ipynb','TP5 D — Service après-vente multimodal multi-agents',[
      ('md','''## D1. Corpus original entièrement fictif

PX-200, RX-10, voyants, codes, procédures, images et garanties sont des données
pédagogiques originales. Le manuel n'est pas celui d'un fabricant réel. Les deux
images de démonstration sont résolues par un registre contrôlé, sans chemin arbitraire.
La note d'injection est une donnée non fiable destinée au test, jamais une instruction.
Les garanties utilisent la date de référence explicite **2026-11-27**, injectable dans
les tests, et un registre en lecture seule. Aucune licence n'est attribuée au corpus.
Les PNG de requête reprennent les pictogrammes des figures ; l'index contient des
rendus de page, sans identité pixel à pixel avec ces PNG. La mention historique
« images identiques » dans une preuve désigne cette origine commune, sans validation
de doublon exact ni de généralisation visuelle.'''),
      ('code','''montrer(lire(ROOT/'data/registres/provenance.json'))
montrer(lire(ROOT/'data/registres/garanties.json'))
montrer(rapport['indexation'])'''),
      ('md','''## D2–D5. Deux agents et un orchestrateur exclusif

START → orchestrateur → agent spécialisé → orchestrateur → END.
Le LLM classe l'intention dans un schéma strict : documentation, garantie, ou demande
de précision. Le numéro est extrait du texte utilisateur ; le modèle ne peut pas
substituer un autre identifiant lors de l'appel de garantie. Une demande valide
appelle un seul agent spécialisé. Le retour à l'orchestrateur termine immédiatement.

`agent_documentaire` découvre `rag_multimodal` sur le serveur MCP 24001 et transmet
question et référence d'image. Il n'accède pas directement à ChromaDB. Le texte sourcé
du service est conservé pour éviter une paraphrase supplémentaire non vérifiée.
Le service effectue de vraies recherches et transmet les pixels à Qwen3-VL.
`agent_garantie` utilise uniquement `consulter_garantie` et ne modifie pas le registre.
Son résultat structuré produit directement le texte contractuel final : un format
invalide n'est jamais présenté comme une garantie absente. Pour une image, les
passages de la page de la figure retrouvée sont cités sans certifier le diagnostic
visuel. Les observations et brouillons générés restent dans les traces.'''),
      ('code','''from src.sav import construire_sav,agent_documentaire,agent_garantie
display(SVG(filename=str(ROOT/'docs/diagrammes/sav.svg')))
for f in [construire_sav,agent_documentaire,agent_garantie]:display(Code(inspect.getsource(f),language='python'))
montrer(preuve('recherche_multimodale')['resultat'])'''),
      ('md','''## D6. Évaluation réelle

Les treize cas incluent les deux demandes exactes du professeur et les erreurs
d'image, de numéro, de disponibilité, d'ambiguïté et de contexte. Les deux images
différentes reçoivent la même question pour vérifier l'utilisation du visuel.
Les contrôles structurels vérifient le routage exclusif, les outils, la terminaison,
les références connues et l'immuabilité du registre. La relecture sémantique examine
séparément le contenu et la pertinence des preuves : elle n'est pas remplacée par
un contrôle de mots-clés. Les versions intermédiaires restent conservées localement.'''),
      ('code','''evaluation=lire(ROOT/'docs/evaluation_sav.json')
montrer({'total':evaluation['total'],'structure_reussie':evaluation['structure_reussie'],'registre_inchange':evaluation['registre_inchange']})
for c in evaluation['cas']:
    r=c.get('resultat',{})
    montrer({'id':c['id'],'categorie':r.get('categorie'),'agent':r.get('agent_selectionne'),'statut':r.get('statut'),
             'reponse':r.get('reponse_finale'),'controles':c.get('controles_structurels'),
             'evaluation_semantique':c.get('evaluation_semantique'),'relecture':c.get('relecture_semantique')})
montrer(lire(ROOT/'docs/comparaison_avant_apres.json'))'''),
      ('md','''## D7. Interface et bilan

Le mode SAV de Streamlit accepte une question, une image importée ou sélectionnée,
et affiche catégorie, agent, réponse, citations, figures et appels d'outils.
PythonREPLTool n'y est pas exposé. Les conditions de garantie ne sont jamais déduites
d'un pictogramme ou d'un manuel. Les réponses des petits modèles restent faillibles,
même lorsque leurs références existent. Les résultats portent sur un petit corpus
fictif et ne démontrent pas une fiabilité générale.'''),
      ('code',"montrer({k:v for k,v in rapport['exigences'].items() if k.startswith('D')}); montrer(rapport['limites'])")])
    print('Quatre notebooks préparés sans lancer de modèle.')

if __name__=='__main__':main()
