# Sources et provenance — TP5

## Ressources pédagogiques du Pr. Mohamed Youssfi

Les deux supports officiels locaux ont été lus intégralement :
`agentic_ai_with_langchain_V3.ipynb` (**111 cellules**) et `demo-langgraph.ipynb`
(**118 cellules**). Leurs sept images ont été inspectées sans être reproduites.
Les originaux restent dans `supports/`, exclus de Git et de l'archive.

- [mcp-demo](https://github.com/mohamedYoussfi/mcp-demo), version consultée
  `7ab112fd8f39ccac625951cb4ae77c3de5a5c37e` : serveur deux outils, port 24000,
  Streamable HTTP et découverte distante par MultiServerMCPClient.
- [agent-rag-as-tool-mcp-v2](https://github.com/mohamedYoussfi/agent-rag-as-tool-mcp-v2),
  version consultée `448615fc0d0bc8ccadddf5c4f5dc49d8241bde75` : RAG exposé comme
  outil distant. Le TP retient le SDK MCP 1.30.0 et FastMCP réellement testés avec
  Python 3.11, au lieu de recopier les contraintes Python 3.13/MCP 2 du dépôt.

Les API OpenAI du support sont remplacées par les modèles Ollama locaux. Les outils
employés et les exemples RH restent des données simulées. Le code, les adaptations,
les corpus et la rédaction sont réalisés pour **Hachoum Mouad avec assistance de Codex**.
Aucune clé intégrée à un support n'est utilisée ou redistribuée.

Les transcriptions françaises des six vidéos sont accessibles et ont été consultées
pour les passages pertinents. Aucun visionnage des vidéos n'est revendiqué et aucune
transcription complète n'est redistribuée :

- [LangChain Agentic AI](https://www.youtube.com/watch?v=Py_pgBfIbu0) : agent,
  sélection dynamique de modèle, outils, middlewares.
- [LangChain Agentic RAG](https://www.youtube.com/watch?v=knU0fSNOo9M) : recherche
  documentaire transformée en outil de l'agent.
- [Bases LangGraph](https://www.youtube.com/watch?v=RVUyZ9yVthk) : état,
  transitions conditionnelles et orchestration.
- [LangGraph Agentic RAG](https://www.youtube.com/watch?v=LTVHV8JLY8E) : fragments,
  contexte documentaire et graphe agent/outils.
- [MCP](https://www.youtube.com/watch?v=Uv68wa74uv0) : transport Streamable HTTP,
  outils distants et clients.
- [Synthèse](https://www.youtube.com/watch?v=VUbNj19QZE0) : orchestration
  multi-agents, mémoire et spécialisation.

## Réutilisation du TP3 et données originales

`src/rag/extraction.py`, `embeddings.py` et `retrieval.py` adaptent les composants
du [TP3 du même dépôt](https://github.com/Mouad200366/IA-Generative-TPs/tree/83a88b85ea5365c992e65f57e3c1a8285ca9829f/TP3/src/tp3rag).
La tokenisation CLIP, les embeddings normalisés, les métadonnées et la fusion RRF
proviennent de ce travail précédent. Le stockage et la configuration sont propres
au TP5. Aucun fichier du TP3 n'est modifié ; ses poids OpenCLIP existants sont lus.

Les PDF PX-200/RX-10, figures, registres et note d'injection sont des ressources
originales fictives créées pour ce TP avec assistance de Codex. Provenance et
empreintes : `data/registres/provenance.json`. Aucun fabricant réel, donnée
personnelle ou condition de garantie réelle n'est représenté. **Aucune licence de
réutilisation n'est attribuée à ces corpus.** Les diagrammes sont originaux et
produits hors réseau à partir des graphes compilés.

Les sorties de recherche web complètes restent locales ; les preuves publiques
conservent leurs titres, URL et statuts sans republier des pages externes.

## Références techniques officielles

- [LangChain — agents](https://docs.langchain.com/oss/python/langchain/agents),
  [middlewares](https://docs.langchain.com/oss/python/langchain/middleware/overview),
  [HITL](https://docs.langchain.com/oss/python/langchain/human-in-the-loop).
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview),
  [développement local et Studio](https://docs.langchain.com/langsmith/local-dev-testing).
- [SDK MCP Python](https://github.com/modelcontextprotocol/python-sdk),
  [Inspector](https://modelcontextprotocol.io/docs/tools/inspector),
  [adapters LangChain](https://github.com/langchain-ai/langchain-mcp-adapters).
- [n8n MCP Client Tool](https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.toolmcp/),
  code du nœud 1.4 inspecté dans la version n8n installée pour confirmer
  `serverTransport=httpStreamable`.
- [Ollama](https://docs.ollama.com/), [Qwen3-VL](https://ollama.com/library/qwen3-vl),
  [Qwen2.5](https://ollama.com/library/qwen2.5),
  [Llama 3.2](https://ollama.com/library/llama3.2) : modèles existants en inférence,
  aucun nouvel entraînement et aucun téléchargement de poids pour ce TP.
- [OpenCLIP](https://github.com/mlfoundations/open_clip),
  [poids LAION ViT-B-32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K),
  [ChromaDB](https://docs.trychroma.com/), [PyMuPDF](https://pymupdf.readthedocs.io/).
- [Tavily](https://docs.tavily.com/), [DDGS](https://github.com/deedy5/ddgs),
  [Streamlit](https://docs.streamlit.io/), [UV](https://docs.astral.sh/uv/),
  [Node.js officiel](https://nodejs.org/), [pytest](https://docs.pytest.org/).

Les versions effectivement utilisées figurent dans `uv.lock` et `resultats_tp5.json`.

Les corrections de fidélité ajoutées avec assistance de Codex combinent CLIP et
identifiants lexicaux exacts sur l'index existant. La restitution cite les extraits
contrôlés ; aucune réponse métier du jeu de tests n'est codée en dur. La garantie
est présentée depuis le retour structuré du véritable outil. Les rapports initiaux
et finaux distinguent contrôles structurels, relecture qualitative et limites
visuelles ; ils ne constituent pas une validation indépendante ni une généralisation.
Les figures indexées sont des rendus de page (1190 × 1204), tandis que les PNG
de requête représentent les panneaux (900 × 460). L'expression historique
« identiques aux figures » désigne leur origine pictographique commune, sans
égalité des pixels ; aucune reconnaissance de doublon exact n'est revendiquée.
