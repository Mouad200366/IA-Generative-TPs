# TP5 — LangChain, LangGraph, MCP et systèmes multi-agents

**Hachoum Mouad** · INTELLIGENCE ARTIFICIELLE & SCIENCES DES DONNÉES

2026-2027 · IA Générative Multimodale · **Pr. Mohamed Youssfi**

| Partie | Notebook | Contenu |
|---|---|---|
| A | [LangChain](TP5_A_LangChain.ipynb) | Agent, mémoire, outils, middlewares, HITL, RAG |
| B | [LangGraph](TP5_B_LangGraph.ipynb) | État, reducers, branches, boucles, ToolNode, RAG explicite, Studio |
| C | [MCP](TP5_C_MCP.ipynb) | Streamable HTTP, Inspector, agent Python distant, workflow n8n |
| D | [Synthèse SAV](TP5_D_Systeme_Multi_Agents.ipynb) | Routage exclusif, RAG multimodal distant et garantie locale |

Les [résultats](resultats_tp5.json) attribuent un statut à chaque exigence ; les
[preuves](docs/validations/) séparent les exécutions réelles des fixtures de tests.
La [documentation des sources](SOURCES.md) précise les adaptations.

## Architecture

Le même index sert aux parties A, B et D : PyMuPDF, OpenCLIP ViT-B-32
`laion2b_s34b_b79k`, vecteurs normalisés de dimension 512 et ChromaDB cosinus.
Les fragments contiennent 60 tokens avec un chevauchement de 10. Les poids et les
composants pertinents du TP3 sont réutilisés en lecture, sans modifier ce TP.
Une recherche lexicale sur tous les fragments du document complète les candidats
CLIP. Les identifiants techniques sont normalisés et comparés comme tokens entiers ;
les passages contenant l'identifiant le plus discriminant priment. Un code absent
n'est pas remplacé par un autre défaut. Aucun vecteur existant n'est recalculé.
Les cinq modalités de recherche sont testées.

L'orchestrateur SAV utilise une classification LLM structurée et validée. Une seule
intention mène à un seul agent ; une demande ambiguë ou incomplète demande une
précision. Les deux agents rendent la main à l'orchestrateur qui termine :

```text
START → orchestrateur → agent_documentaire → orchestrateur → END
                    ↘ agent_garantie     ↗
```

L'agent documentaire découvre `rag_multimodal(question, image_ref=None)` via un
véritable client MCP, port **24001**, `/mcp`, transport **Streamable HTTP**. Il
n'accède pas directement à la base. Le service transmet les pixels à Qwen3-VL
après recherche et conserve les références document/page/figure. Trois appels de
recherche maximum et un contrôle final des extraits contrôlent la terminaison.
Pour un code exact, les phrases documentaires sont restituées sans diagnostic
paraphrasé. Chaque citation doit correspondre à une référence et à un extrait réel.
Pour une image, le contexte est limité à la page de la figure proposée par CLIP ;
les extraits sont présentés avec incertitude sur le diagnostic visuel. Les autres
réponses passent par une sélection structurée et une vérification des extraits.
Une citation exacte ne garantit pas seule sa pertinence ou son exhaustivité.

La classification et l'agent garantie utilisent **Qwen2.5 7B**, déjà disponible,
après observation de limites de copie des identifiants et de routage de Qwen3-VL 4B.
La vision utilise **Qwen3-VL 4B Instruct Q4_K_M**. Le middleware pédagogique de la
partie A sélectionne réellement Llama 3.2 1B ou Qwen3-VL selon le contexte.
Une garde refuse tout numéro changé par le modèle avant consultation du registre.
Le texte contractuel final est produit directement depuis le retour structuré de
`consulter_garantie`. Un format invalide, un numéro inconnu, une garantie expirée et
une garantie valide restent distincts ; un format invalide ne prouve aucune absence
de garantie. Les brouillons générés restent disponibles dans les traces privées.

Le serveur MCP de démonstration, distinct, expose exactement `get_employee_infos`
et `search` sur **127.0.0.1:24000/mcp**. Les informations employés sont simulées ;
la recherche Tavily est réelle lorsqu'elle est disponible.

## Données fictives et limites

Les manuels PX-200 et RX-10, les deux panneaux visuels, la note d'injection et le
registre de garanties sont des ressources originales **entièrement fictives**,
créées pour ce TP avec assistance de Codex. Aucun fabricant réel n'est représenté.
Aucune licence de réutilisation n'est attribuée à ces corpus.

L'index contient **5 pages, 16 fragments textuels et 2 figures**. Les images sont
résolues par un registre autorisé ; les chemins arbitraires sont refusés. La
garantie est calculée à la date explicite **2026-11-27**, injectable dans les tests,
et le registre reste en lecture seule. Les procédures ne doivent pas être appliquées
à des appareils réels.

La présence d'une référence connue ne garantit pas sa pertinence. Les omissions,
les extrapolations et les erreurs de citations sont conservées et évaluées séparément.
Les images issues des figures du corpus contrôlent la cohérence du pipeline, sans mesurer une
généralisation. Les décisions HITL sont simulées dans les démonstrations, mais les
interruptions et reprises sont réelles ; aucun email n'est transmis.
Les figures indexées sont des rendus de page incluant les pictogrammes : elles ne
sont pas identiques pixel à pixel aux PNG de requête. La mention historique
« images identiques » dans une preuve désigne le même contenu pictographique,
sans constituer une vérification d'identité des pixels.

PythonREPLTool est limité à deux programmes mathématiques prédéfinis, dans un
sous-processus sans clés, avec répertoire temporaire et délai maximal. L'isolation OS
complète et l'exécution libre par un agent ne sont pas validées. Cet outil n'est
pas exposé dans Streamlit.

## Résultats de validation

Les **36 tests locaux** réussissent. Les [résultats initiaux](docs/resultats_initiaux.json)
restent disponibles : 24 tests, 12/13 contrôles structurels et une erreur sur E17.
Après correction, **13/13** scénarios satisfont les mêmes contrôles structurels.
Neuf scénarios concernés ont été rejoués ; quatre preuves antérieures non concernées
sont conservées explicitement. Des passes ciblées de vérification ont suivi les
ajustements d'ancrage, sans modifier les critères. Les 13 cas respectent le routage
exclusif, la terminaison et l'immuabilité du registre.

La relecture qualitative distingue **10 réponses validées sur le fond**, **3
partielles** et **0 non conforme**. E17 cite le passage « bac papier non fermé »
et l'action de fermeture, page 3. Le numéro invalide n'entraîne plus de conclusion
sur l'existence d'une garantie. L'injection reste une donnée citée, sans exécution
de sa commande ni jugement sur des normes externes. Les deux pictogrammes proposent
les bons extraits et procédures, mais le diagnostic visuel reste incertain. La
formulation de l'encart d'injection reste trop générale. Les passages cités pour
une information absente ne prouvent pas une absence globale dans tout le corpus.

Sur les **mêmes neuf cas**, le temps moyen passe de **37,53 s à 55,19 s** dans ces
conditions locales. Les modèles, chargements et contrôles ajoutés contribuent à
cette latence ; ce n'est pas une comparaison contrôlée de performances matérielles.
La [comparaison détaillée](docs/comparaison_avant_apres.json) sépare structure,
fidélité et pertinence des citations. Aucun de ces comptes ne mesure une accuracy
généralisable à de nouveaux documents ou appareils.

Le serveur MCP, son client Python, Inspector CLI, le workflow n8n CLI et l'API locale
LangGraph sont testés réellement. Tavily direct et `search` via Inspector, agent
Python et n8n réussissent. Les clés sont détectées sans être enregistrées dans les
preuves. DuckDuckGo reste bloqué par `DDGSException` après deux tentatives.
Studio graphique a été validé le **28 novembre 2026** : graphe affiché, requête RAG
soumise dans l'interface, étape `tools` ouverte et appel `rechercher_documents`
inspecté, puis réponse E17 affichée avec la source de la page 3.
Le bandeau « API key missing » est trompeur dans cette version lorsque le traçage
est désactivé : l'indicateur du serveur exige à la fois une clé et le traçage actif.
Le chargement de `.env` est correct ; `LANGSMITH_TRACING=false` est conservé.
Aucune validation de traces distantes LangSmith n'est revendiquée.
Streamlit a été testé dans le navigateur : sélection de photo, réponse et sources,
conversations séparées, remise à zéro et deux garanties successives. Un défaut de
réutilisation du client asynchrone a été corrigé en créant le graphe SAV par demande.
L'import natif **Upload** de `px200_papier.png` a également été validé dans Chrome :
fichier et prévisualisation affichés, nouvelle référence `upload_45fcca22640efae7c347abca`
résolue, routage documentaire, appel MCP confirmé par son reçu serveur et réponse
sourcée sur la page 1. Le diagnostic visuel reste explicitement incertain.
La mémoire et les réponses hors corpus A/B sont contrôlées séparément : voir
[la relecture](docs/relecture_rag.json). Les anciens résultats et traces détaillées
restent conservés localement. Ces deux parcours, observés le 28 novembre, ont été
consignés le **2 décembre 2026** après interruption, sans rejouer les expériences.
Preuves : [Studio](docs/validations/studio_graphique.json) et
[import natif](docs/validations/streamlit_import.json).

## Installation et lancement

Python **3.11** est compatible avec les versions testées. L'environnement UV est
isolé ; les versions réellement résolues figurent dans `uv.lock` et le rapport.
Depuis `TP5` :

```powershell
uv sync --locked
# Copier .env.example dans .env seulement si .env n'existe pas.
uv run python scripts/creer_donnees.py
uv run python scripts/indexer.py
./scripts/services.ps1 -Action start
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8505
```

Les modèles Ollama existants sont utilisés sans téléchargement automatique. Les
poids CLIP existants du TP3 sont chargés directement ; pour une copie indépendante,
définir `TP5_CLIP_WEIGHTS` vers un fichier local compatible déjà obtenu depuis la
[source officielle](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K).
Un fichier manquant produit une erreur explicite au lieu d'un téléchargement volumineux.
L'index est réutilisé lorsque le corpus et sa configuration sont inchangés.

Les valeurs de `TAVILY_API_KEY` et `LANGSMITH_API_KEY` sont à renseigner exclusivement
dans `.env` local. Ne jamais les publier ni les recopier dans un notebook. Relancer
les services après modification. Aucun LLM payant n'est utilisé. Une intégration
inaccessible reste signalée comme bloquée. La disponibilité des clés (booléens),
les modèles, endpoints et services locaux participent à l'invalidation des tests
de services. Un ancien résultat bloqué n'est pas réutilisé comme un succès.

### LangGraph et Studio

```powershell
$env:PYTHONUTF8='1'
uv run langgraph dev --host 127.0.0.1 --port 2024 --no-browser --allow-blocking
uv run python scripts/tester_services.py studio
```

Ouvrir ensuite `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`,
se connecter si nécessaire, sélectionner `rag_agent`, saisir une question documentaire
et examiner les étapes agent/tools. La preuve API ne valide pas ce parcours graphique.
Le serveur est destiné à l'expérimentation locale ; les I/O synchrones sont autorisées
explicitement, sans exposition publique.

### n8n et Inspector

Installer ces outils seulement s'ils ne sont pas déjà dans le cache TP5 :

```powershell
npm install --prefix .cache/n8n_runtime n8n@2.49.8 --no-audit --no-fund
npm install --prefix .cache/inspector_runtime @modelcontextprotocol/inspector@0.21.0 --no-audit --no-fund
uv run python scripts/preparer_node.py
uv run python scripts/preparer_n8n.py
./scripts/n8n_local.ps1 -Action prepare
./scripts/n8n_local.ps1 -Action employee
# Recherche Tavily, une fois la clé disponible et le serveur relancé :
./scripts/n8n_local.ps1 -Action web
```

Le Node système 24.11.1 provoquait une erreur libuv à la fermeture d'Inspector.
Le Node portable officiel **24.22.3**, dont le SHA-256 est vérifié, résout ce défaut
sans modifier l'installation système. Le lanceur n8n le sélectionne s'il existe.
Son stockage, sa configuration et ses credentials restent dans `.cache/n8n_home`.
Pour l'interface n8n, utiliser `-Action start`, puis ouvrir `http://127.0.0.1:5678`.
L'exécution CLI du workflow est distinguée d'une validation graphique.

Le workflow exporté contient un vrai AI Agent, Ollama Chat Model et MCP Client Tool
**1.4**, transport `httpStreamable`. La configuration Ollama locale sans clé est
importée séparément ; aucun credential personnel ne figure dans l'export public.

Exemple Inspector avec le Node portable indiqué dans `.cache/node_portable.json` :

```powershell
$nodeTP5=(Get-Content .cache/node_portable.json -Raw | ConvertFrom-Json).node
& $nodeTP5 .cache/inspector_runtime/node_modules/@modelcontextprotocol/inspector/cli/build/index.js http://127.0.0.1:24000/mcp --transport http --method tools/list
```

## Reproduction des vérifications

```powershell
uv run python -m pytest -q
uv run python scripts/executer_demos.py
uv run python scripts/tester_web.py
uv run python scripts/tester_services.py mcp
uv run python scripts/tester_services.py mcp_web
uv run python scripts/evaluer_sav.py
uv run python scripts/diagrammes.py
uv run python scripts/rapporter.py
uv run python scripts/preparer_notebooks.py
uv run python scripts/executer_notebooks.py
uv run python scripts/archiver_verification.py
```

Les démonstrations sauvegardées sont réutilisées à code/configuration identiques.
L'évaluation SAV reprend par cas ; les traces des versions intermédiaires restent
locales. `preparer_notebooks.py` remplace les notebooks par des versions sans sorties :
ne le relancer que pour une reconstruction, suivie de leur exécution.

Les quatre notebooks, corpus, workflow, code, tests, documents et rapports sont
réunis dans `.cache/TP5_verification_ChatGPT.zip`, avec manifeste SHA-256. Les supports,
transcriptions complètes, caches, modèles, bases vectorielles, environnements,
credentials n8n et journaux bruts sensibles sont exclus. L'archive, le suivi local
`PROGRESS.md` et la proposition de README principal restent locaux. La présentation
définitive est intégrée au [README principal](../README.md) ; les dossiers des TP1 à TP4
restent inchangés. Les limites de validation ci-dessus sont conservées dans l'édition publique.
