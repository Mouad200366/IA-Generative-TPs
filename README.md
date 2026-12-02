# Travaux pratiques — IA Générative Multimodale

Ce dépôt regroupe les cinq travaux pratiques du module **IA Générative Multimodale**.
Il rassemble les notebooks, les explications, les résultats d'expérimentation et
les fichiers nécessaires à leur reproduction. Les cinq TPs sont réalisés et publiés,
avec leurs résultats, références et limites scientifiques respectifs.

Le premier TP porte sur les bases de PyTorch et l'apprentissage supervisé :
manipulation des données, construction de réseaux, entraînement, évaluation et
sauvegarde des modèles. Ces compétences constituent un préalable à l'étude des
modèles génératifs et multimodaux.

## Technologies utilisées

- **Python 3.12** pour le TP1 et **Python 3.11 avec UV** pour les TP2 à TP5 ; notebooks Jupyter.
- **PyTorch** et **torchvision** pour les modèles, l'entraînement et MNIST.
- **CUDA** si un GPU compatible est disponible ; exécution sur CPU sinon.
- **NumPy** et **scikit-learn** pour les données Iris, leur préparation et les métriques.
- **Matplotlib** pour les graphiques et matrices de confusion.
- **nbformat** et **nbclient** pour la création, la validation et l'exécution des notebooks.
- **LangChain**, **LangGraph**, **MCP Streamable HTTP**, **Ollama**, **Streamlit** et **n8n** pour les agents du TP5.

Les versions utilisées pour le TP1 sont indiquées dans
[`TP1-Bases-PyTorch/requirements.txt`](TP1-Bases-PyTorch/requirements.txt).

## Suivi des travaux pratiques

| TP | Sujet | État | Accès |
|---|---|---|---|
| TP1 | Bases de PyTorch | Terminé, exécuté et vérifié | [Notebook](TP1-Bases-PyTorch/TP1_IA_Generative.ipynb) · [Documentation](TP1-Bases-PyTorch/README.md) |
| TP2 | Modèles génératifs PyTorch : MNIST, AE et VAE | Terminé, exécuté et vérifié | [Notebook](TP2/TP2_Modeles_Generatifs.ipynb) · [Documentation](TP2/README.md) |
| TP3 | RAG multimodal et agentique | Terminé, exécuté et vérifié | [Notebook](TP3/TP3_RAG_Multimodal_Agentique.ipynb) · [Documentation](TP3/README.md) |
| TP4 | Architecture Transformer : RNN, LSTM, GPT et BERT | Terminé, exécuté et vérifié | [Notebook](TP4/TP4_Architecture_Transformer.ipynb) · [Documentation](TP4/README.md) |
| TP5 | LangChain, LangGraph, MCP et systèmes multi-agents | Terminé, exécuté et vérifié, avec limites documentées | [Quatre notebooks et documentation](TP5/README.md) |

## Organisation du dépôt

```text
IA-Generative-TPs/
├── README.md
├── .gitignore
├── .gitattributes
├── TP1-Bases-PyTorch/
│   ├── TP1_IA_Generative.ipynb
│   ├── mnist_mlp.pth
│   ├── mnist_cnn.pth
│   ├── mnist_cnn_dropout.pth
│   ├── requirements.txt
│   └── README.md
├── TP2/
│   ├── TP2_Modeles_Generatifs.ipynb
│   ├── pyproject.toml / uv.lock / .python-version
│   ├── resultats_tp2.json
│   ├── poids/ / figures/
│   ├── executer_notebook.py
│   └── README.md / SOURCES.md
├── TP3/
│   ├── TP3_RAG_Multimodal_Agentique.ipynb
│   ├── app.py / mcp_server.py / mcp_client.py
│   ├── src/ / tests/ / docs/ / tools/
│   ├── pyproject.toml / uv.lock / .python-version
│   └── README.md / SOURCES.md / resultats_tp3.json
├── TP4/
│   ├── TP4_Architecture_Transformer.ipynb
│   ├── modeles.py / donnees.py / entrainement.py / experiences.py
│   ├── corpus.txt / corpus_bert.txt
│   ├── poids/ / figures/ / tests/
│   ├── pyproject.toml / uv.lock / .python-version
│   └── README.md / SOURCES.md / resultats_tp4.json
└── TP5/
    ├── TP5_A_LangChain.ipynb / TP5_B_LangGraph.ipynb
    ├── TP5_C_MCP.ipynb / TP5_D_Systeme_Multi_Agents.ipynb
    ├── src/ / scripts/ / tests/ / docs/
    ├── app.py / studio_graph.py / langgraph.json
    ├── mcp_demo_server.py / mcp_rag_server.py / n8n/
    ├── data/manuels/ / data/images/ / data/registres/
    ├── pyproject.toml / uv.lock / .python-version / .env.example
    └── README.md / SOURCES.md / resultats_tp5.json
```

Les 11 graphiques du TP1 sont intégrés au notebook. Aucun fichier de figure
externe n'est nécessaire pour consulter les résultats. Les supports de cours
et le notebook original du professeur restent locaux et ne sont pas publiés.

## TP1 — Bases de PyTorch

Le [notebook final exécuté](TP1-Bases-PyTorch/TP1_IA_Generative.ipynb) contient
quatre exercices, avec les réponses aux questions et les interprétations en français.

1. **Régression linéaire multiple — salaire.** Génération de 300 salariés fictifs,
   séparation 80/20 et standardisation sur le seul entraînement. Modèle
   `nn.Linear(2, 1)`, MSE et SGD avec `lr=0.05` pendant 500 époques. Évaluation
   par MAE en DH, prédiction d'un nouveau salaire et retour aux coefficients
   dans les unités d'origine.
2. **Classification Iris.** Séparation stratifiée 80/20, `StandardScaler`, MLP
   4 → 16 → ReLU → 3, entropie croisée et Adam avec `lr=0.01` pendant 200 époques.
   Comparaison à `nn.Linear(4, 3)`, matrice de confusion et prédiction d'une fleur.
3. **MLP MNIST.** Architecture `Flatten → Linear(784,128) → ReLU → Linear(128,10)`.
   Adam avec `lr=0.001` pendant cinq époques, lots de 64 au train et 256 au test.
   Accuracy, Precision, Recall et F1 macro, visualisation des erreurs et
   vérification des prédictions après sauvegarde/rechargement.
4. **CNN MNIST.** Deux convolutions à 16 et 32 canaux, ReLU et max pooling, puis
   couches linéaires 1568 → 128 → 10. Normalisation `(0.1307, 0.3081)`, Adam avec
   `lr=0.001` pendant trois époques, puis expérience avec Dropout `p=0.5` avant
   la dernière couche linéaire. Comparaison avec le MLP et sauvegarde des poids.

### Résultats réels du TP1

| Expérience | Résultat sur le jeu de test |
|---|---|
| Régression salaire | MAE : **381,64 DH** |
| Nouveau salarié : 7 ans, expertise 4/5 | Salaire prédit : **14 201,94 DH** |
| Coefficients du salaire | Ancienneté : **592,66 DH/an** ; expertise : **1 490,75 DH/niveau** ; biais : **4 090,30 DH** |
| Iris — MLP | Accuracy : **100 %** sur 30 fleurs |
| Iris — modèle linéaire | Accuracy : **90 %** sur les mêmes 30 fleurs |
| MNIST — MLP | Accuracy : **97,35 %** ; Precision macro : **97,36 %** ; Recall macro : **97,33 %** ; F1 macro : **97,33 %** |
| MNIST — CNN | Accuracy : **98,48 %** |
| MNIST — CNN avec Dropout | Accuracy : **98,93 %** |

Ces mesures proviennent d'une exécution complète sur **NVIDIA GeForce RTX 3060
Laptop GPU**, avec Python 3.12.14, PyTorch 2.9.1+cu128 et torchvision 0.24.1+cu128.
Les 26 cellules Python ont été exécutées dans l'ordre depuis un noyau neuf.
Les prédictions des MLP et CNN rechargés sont identiques sur les 10 000 images
de test. Les résultats et les graphiques sont déjà enregistrés dans le notebook.

Les graines sont fixées à 42. Des versions ou un matériel différents peuvent
néanmoins modifier les valeurs numériques. La comparaison MLP/CNN porte sur
les protocoles imposés par le TP : cinq contre trois époques et des
prétraitements différents. Elle n'isole donc pas l'effet de la seule architecture.

## TP2 — Modèles génératifs avec PyTorch

Le [notebook exécuté](TP2/TP2_Modeles_Generatifs.ipynb) compare la classification,
la reconstruction et la génération sur MNIST. Il respecte les architectures du
Pr. Mohamed Youssfi : classifieur 784 → 128 → 10 (3 époques), AE
784 → 128 → 32 → 2 et décodeur symétrique (5 époques), puis VAE
784 → 256 → 64, mu/logvar de dimension 2 et décodeur 2 → 64 → 256 → 784
(20 époques, BCE+KL, beta=1). Tous utilisent Adam avec lr=0.001 et des lots de 128.
Il inclut les reconstructions, les espaces latents, un prototype AE, 20 tirages VAE
et une grille latente 15 × 15. Les GAN et la diffusion restent hors périmètre.

| Expérience | Résultat sur les 10 000 images de test |
|---|---|
| Classifieur — 3 époques | Accuracy torcheval : **96.49 %** (9649/10 000) |
| AE — 5 époques | MSE/pixel : **0.044107** |
| VAE — 20 époques | BCE/image : **137.6209** ; KL/image : **6.4156** ; total/image : **144.0365** |
| VAE — reconstruction à partir de mu | MSE/pixel : **0.037783** |

Calculs réalisés sur **NVIDIA GeForce RTX 3060 Laptop GPU**, Python 3.11.9,
torch 2.9.1+cu128 et torchvision 0.24.1+cu128.
Les 16 cellules Python ont été exécutées depuis un noyau neuf,
avec 9 graphiques intégrés. Les sauvegardes des trois modèles ont été vérifiées sur tout le test.
Les unités des pertes AE et VAE diffèrent ; consulter les explications et limites
dans la [documentation du TP2](TP2/README.md).

Les architectures et le code pédagogique sont adaptés du support officiel du
**Pr. Mohamed Youssfi**. Les résultats proviennent d’une exécution locale ; les
[sources et références](TP2/SOURCES.md) précisent l’origine des éléments utilisés.

Pour reproduire le TP2, utiliser son environnement isolé :

```powershell
cd TP2
uv sync --locked
uv run python executer_notebook.py
```

<!-- TP3:START -->
## TP3 — RAG multimodal et agentique

Le [notebook exécuté](TP3/TP3_RAG_Multimodal_Agentique.ipynb) suit les sept étapes
du support du Pr. Mohamed Youssfi : extraction PyMuPDF, embeddings OpenCLIP
ViT-B-32/laion2b_s34b_b79k (512 dimensions, chunks 60 tokens/chevauchement 10),
ChromaDB persistante, recherche multimodale, génération locale et agent LangGraph.
Il comprend une interface Streamlit et un service de recherche MCP stdio.
Le développement est terminé. L'édition publique conserve les résultats numériques
et le code ; les figures de l'article et les passages reproduits sont retirés des
sorties et rapports. Voir les [notes de publication](TP3/PUBLICATION.md).

Le corpus fourni contient **11 pages**, indexées en **171 chunks et 2 figures complètes**.
Les **15 scénarios agent** ont été exécutés avec Qwen3-VL 4B Instruct Q4_K_M local.
La recherche retrouve une page/figure annotée dans **13/13 cas**,
avec un test d’image identique inclus ; ce résultat ne mesure pas une généralisation.
Les contrôles de motifs donnent **11/15** (référence initiale : **11/15**), sans constituer une accuracy sémantique.
Le budget de trois appels est contrôlé ; Streamlit et MCP sont testés réellement.
La relecture qualitative relève encore des omissions et des citations insuffisantes.
Le sélecteur natif d’import de fichiers reste à vérifier manuellement dans le navigateur.

Depuis `TP3` : `uv sync --locked`, puis `uv run streamlit run app.py` pour l’interface,
ou `uv run python mcp_client.py` pour l’agent via MCP. Les sources, commandes et
limites figurent dans la [documentation du TP3](TP3/README.md).
<!-- TP3:END -->

## TP4 — Architecture Transformer : RNN, LSTM, GPT et BERT

Le [notebook exécuté](TP4/TP4_Architecture_Transformer.ipynb) suit les exemples et
les trois exercices du Pr. Mohamed Youssfi. Il compare RNN, LSTM et Transformer
sur une sinusoïde, présente GPT-2 et BERT multilingue en inférence, puis entraîne
un Transformer énergétique, un mini-GPT et un mini-BERT depuis zéro.

| Modèle | Résultat définitif |
|---|---|
| RNN sinus | MSE test : **2,763 × 10⁻⁵** |
| LSTM sinus | MSE test : **2,502 × 10⁻⁶** |
| Transformer sinus | MSE test : **5,518 × 10⁻⁶** |
| EnergyTransformer | MAE test : **0,339984 kW** ; RMSE : **0,487630 kW** |
| Mini-GPT | Entropie croisée de validation : **1,147713 par caractère** |
| Mini-BERT | Exactitude MLM sur les positions sélectionnées : **54,17 %** |

Les trois modèles sinus utilisent les mêmes 40 cibles de test. Sur les 4 932 cibles
énergétiques, le Transformer améliore la persistance et la référence journalière
en MAE et RMSE. GPT-2 génère 50 nouveaux tokens ; BERT propose « capitale » en tête
pour les deux phrases étudiées. Les six sauvegardes et rechargements sont vérifiés.
Le notebook comprend 8 cellules Python exécutées sans erreur, 8 graphiques et les
11 réponses de réflexion ; les **13 tests automatisés** réussissent, dont les
contrôles de causalité et de padding.

Les corpus originaux restent petits et présentent des patrons récurrents ; les
générations peuvent être incorrectes. La validation sert au choix des modèles de
langage et ne constitue pas un test indépendant. Les données énergétiques concernent
un seul foyer ; la fenêtre de 168 heures reste une piste non expérimentée.
La [documentation du TP4](TP4/README.md) et les [sources](TP4/SOURCES.md) décrivent
les protocoles, les limites et les attributions.

Depuis `TP4`, utiliser `uv sync --locked`, puis `uv run python preparer_ressources.py`
et `uv run python executer_notebook.py` pour reproduire les expériences. Le notebook,
les graphiques, les petits poids et les résultats sont déjà disponibles pour consultation.

## TP5 — LangChain, LangGraph, MCP et systèmes multi-agents

Le TP5 adapte les supports du **Pr. Mohamed Youssfi** avec des modèles Ollama
locaux et des manuels, images, employés et garanties entièrement fictifs.

| Partie | Notebook exécuté |
|---|---|
| A — LangChain : agents, mémoire, outils, middlewares et HITL | [LangChain](TP5/TP5_A_LangChain.ipynb) |
| B — LangGraph : état, routage, outils et RAG explicite | [LangGraph](TP5/TP5_B_LangGraph.ipynb) |
| C — MCP Streamable HTTP, client Python et workflow n8n | [MCP](TP5/TP5_C_MCP.ipynb) |
| D — Service après-vente multimodal multi-agents | [Synthèse SAV](TP5/TP5_D_Systeme_Multi_Agents.ipynb) |

Un index commun PyMuPDF/OpenCLIP/Chroma contient **5 pages, 16 fragments textuels
et 2 figures**. La recherche combine CLIP et identifiants lexicaux exacts, sans
recalcul des embeddings existants. L'orchestrateur sélectionne un seul agent
documentaire distant via MCP ou un agent de garantie local, puis termine.
Les informations contractuelles sont restituées depuis le résultat structuré
de l'outil en lecture seule, à la date de référence **2026-11-27**.

Les **4 notebooks** totalisent **22 cellules Python exécutées sans erreur**.
Les **36 tests automatisés** réussissent. Les **13/13 contrôles structurels SAV**
réussissent avec des critères inchangés ; ils ne constituent pas une exactitude
sémantique de 100 %. La relecture qualitative par Codex, non indépendante,
distingue **10 réponses validées, 3 partielles et aucune non conforme**.
Les [comparaisons avant/après](TP5/docs/comparaison_avant_apres.json) conservent
les résultats initiaux et les limites des réponses et citations.

Tavily direct, MCP Inspector, l'agent Python et le workflow n8n sont testés
réellement. Studio et l'import natif d'image Streamlit ont été vérifiés dans le
navigateur. **DuckDuckGo reste bloqué**, le **diagnostic visuel reste incertain**,
PythonREPLTool est limité à deux programmes prédéfinis, le **traçage distant
LangSmith n'est pas validé**, et la validation **n8n est effectuée en CLI**.
Ces résultats sur un petit corpus fictif ne démontrent pas une généralisation.

Depuis `TP5`, utiliser son environnement UV ; la [documentation](TP5/README.md)
donne les commandes d'installation, de lancement du notebook, de Streamlit et
des services MCP/Studio. Les [sources](TP5/SOURCES.md) précisent les adaptations
et la provenance des ressources originales, sans nouvelle licence attribuée.
Les clés, supports originaux, modèles, caches et bases vectorielles restent locaux.

Les instructions ci-dessous concernent le **TP1** ; les TP2 à TP5 possèdent leurs
propres dépendances et environnements.

## Installation et exécution du TP1

Pour consulter le travail, ouvrir le notebook sur GitHub, dans JupyterLab ou
dans VS Code : aucun entraînement supplémentaire n'est nécessaire.

Pour reproduire les expériences, utiliser **Python 3.12 64 bits**. Depuis la
racine du dépôt, dans PowerShell :

```powershell
py -3.12 -m venv .venv
```

Installer les roues PyTorch correspondant au matériel. Pour un GPU NVIDIA
et un pilote compatible CUDA 12.8 :

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
```

Pour une installation CPU, utiliser à la place :

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
```

Installer les autres dépendances et lancer JupyterLab :

```powershell
.\.venv\Scripts\python.exe -m pip install -r TP1-Bases-PyTorch\requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --prefix .\.venv --name tp-ia-generative --display-name "Python (TP IA Générative)"
.\.venv\Scripts\python.exe -m jupyterlab TP1-Bases-PyTorch\TP1_IA_Generative.ipynb
```

Choisir le noyau **Python (TP IA Générative)**. Pour une nouvelle exécution,
utiliser **Restart Kernel and Run All Cells**, avec `TP1-Bases-PyTorch` comme
répertoire courant du notebook.

MNIST sera téléchargé au premier lancement dans le sous-dossier `data/MNIST/`
du TP1 si nécessaire. Un accès Internet est alors requis. Le jeu complet comprend
60 000 images d'entraînement et 10 000 images de test. Iris est fourni avec
scikit-learn. Une nouvelle exécution réentraîne les modèles et réécrit leurs
poids ; elle crée également les figures PNG et un fichier de résultats JSON.

La [documentation détaillée du TP1](TP1-Bases-PyTorch/README.md) précise le
rechargement des modèles et l'interprétation des métriques. Chaque TP dispose
de sa propre documentation et de ses dépendances dans son dossier.
