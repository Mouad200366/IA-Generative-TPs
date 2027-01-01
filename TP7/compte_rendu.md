# TP7 - Compte rendu

**Hachoum Mouad - IA Générative Multimodale**  
Références : deux notebooks et PDF du **Pr. Mohamed Youssfi** ; modèle `Qwen/Qwen2.5-VL-3B-Instruct`. Adaptation et exécution assistées par Codex.

## Protocole et données
Jeu original dans `factures\factures` : 242 lignes d'entraînement dont 2 répétitions exactes ignorées en mémoire ; **240 factures uniques, 30 validations, 30 tests**. Les 300 images sont lisibles et disjointes entre partitions. Empreintes originales inchangées.

QLoRA NF4 avec double quantification, calcul torch.bfloat16, rang 8, alpha 16, dropout 0,05, cibles `q_proj` et `v_proj`. Deux époques, taux initial 10⁻⁴, micro-lot 1, accumulation 4, gradient checkpointing et perte sur la complétion uniquement. Aucune troncature d'entraînement. Budget image 301056 pixels, génération gloutonne limitée à 2 024 tokens ; mêmes consigne, précision et prétraitement avant/après. Aucun réglage sur le test.

## Exécution réelle
- 120 mises à jour, 2 époques ; **4605.16 s**, soit 76.75 min.
- Pic CUDA alloué **3.923 Gio** ; réservé 8.545 Gio.
- Meilleur checkpoint sur perte de validation uniquement : `checkpoints\checkpoint-120`, perte 0.006231.
- Adaptateur et processeur sauvegardés puis rechargés avant les 30 tests finaux.

## Reprise technique
Un incident initial FP32/BF16 a produit 30 erreurs techniques, toutes conservées dans `resultats/predictions_base_incident_precision.jsonl`. Après correction générique par autocast, le modèle de base gelé a été rechargé indépendamment pour reprendre le test, sans modifier ses poids ni réentraîner l’adaptateur. Les deux évaluations finales utilisent le même contexte BF16. Ces tentatives techniques initiales sont distinctes de la comparaison opérationnelle complète de 30 factures par modèle.

## Résultats sur les 30 tests
| Métrique | Avant (%) | Après (%) | Gain (points) |
|---|---:|---:|---:|
| JSON valide | 0.00 | 100.00 | +100.00 |
| Schéma conforme | 0.00 | 100.00 | +100.00 |
| Champs exacts | 0.00 | 98.89 | +98.89 |
| Facture exacte | 0.00 | 80.00 | +80.00 |
| Numéro exact | 0.00 | 100.00 | +100.00 |
| TTC exact | 0.00 | 96.67 | +96.67 |
| Lignes intégralement exactes | 0.00 | 86.67 | +86.67 |
| Articles exacts (ordre respecté) | 0.00 | 96.50 | +96.50 |

Aucun échec exclu : JSON invalides 30/30 avant, 0/30 après ; erreurs d'exécution 0/30 et 0/30 ; troncatures 0/30 et 0/30.

JSON valide : syntaxe stricte. Schéma : 12 clés, objets imbriqués, listes, dates ISO et types. Champs exacts : moyenne sur les 30 factures du rapport entre feuilles identiques et union des feuilles attendues/prédites ; aucune correction des valeurs. Lignes exactes : tableau complet identique. Articles exacts : lignes identiques à leur position, avec les lignes manquantes/supplémentaires au dénominateur.

30/30 sorties de base commencent par des balises Markdown. Leur score strict nul ne signifie pas que toutes les valeurs lues sont fausses : il mesure ici une sortie directement exploitable, sans réparation. La conformité structurelle après adaptation reste distincte de l’exactitude intégrale des factures.

## Convergence et erreurs
Perte d'entraînement moyenne des cinq premières/dernières mesures : 0.076984 → 0.004698. Validation : 0.008435 → 0.006231. La perte de validation diminue entre les deux époques. Deux mesures ne suffisent pas à exclure un surapprentissage.

Champs les plus souvent erronés après adaptation : lignes.*.montant_ht (3), lignes.*.designation (2), fournisseur.ville (2), client.adresse (2), client.nom (1), lignes.*.prix_unitaire_ht (1).

- `facture_00281.jpg` : `client.nom`, attendu `Kenzia Services SARL`, obtenu `Kénitra`.
- `facture_00070.jpg` : `lignes.6.designation`, attendu `Station d’accueil`, obtenu `Station d'accueil`.
- `facture_00114.jpg` : `total_ttc`, attendu `22510.25`, obtenu `22610.25`.

Deux nouvelles factures **synthétiques**, créées uniquement pour l'inférence après entraînement, sont évaluées séparément : JSON 2/2 ; factures exactes 0/2. Elles ne valident pas des factures réelles et ne sont pas ajoutées au test principal. Erreurs observées sur ces nouveaux exemples : numero (2), client.nom (1), lignes.*.designation (1). Aucune de ces sorties n’est corrigée.

- `facture_synthetique_01.png` : `numero`, attendu `DEMO-2027-001`, obtenu `FACTURE DEMO-2027-001`.
- `facture_synthetique_01.png` : `client.nom`, attendu `Laboratoire Horizon Fictif`, obtenu `Labratoire Horizon Fictif`.
- `facture_synthetique_02.png` : `numero`, attendu `DEMO-2027-002`, obtenu `FACTURE DEMO-2027-002`.
- `facture_synthetique_02.png` : `lignes.1.designation`, attendu `Boite de stylos`, obtenu `Boîte de stylos`.

## Limites et améliorations
Petit test de 30 documents, présentations proches ; généralisation à d'autres fournisseurs ou scans réels non démontrée. Le redimensionnement peut effacer les petits caractères et NF4 ajoute une approximation numérique. Deux époques donnent peu de recul sur le surapprentissage. Le pic de mémoire réservé déclaré par PyTorch (8.545 Gio) dépasse les 6 Gio physiques, bien que le pic alloué soit de 3.923 Gio : la réservation est une mesure distincte et cette expérience ne démontre pas un plafond strict de 6 Gio pour toute la mémoire réservée. Des latences ponctuellement très élevées ont été mesurées et restent dans les fichiers bruts. Une faible perte en teacher forcing ne garantit pas une génération intégralement fidèle. JSON conforme ne garantit pas une extraction fidèle.

Pistes non expérimentées : plus de mises en page annotées, factures réelles autorisées, résolution supérieure sur matériel adapté, scans bruités, contraintes de schéma à l'inférence et vérifications arithmétiques avec validation humaine.

## Livrables
Notebook exécuté `TP7_Fine_Tuning_Multimodal.ipynb` ; quatre courbes et comparaison dans `graphiques/` ; sorties brutes, tableau et historique dans `resultats/` ; adaptateur/processeur dans `adaptateur/`, checkpoints dans `checkpoints/` ; deux factures fictives annotées dans `nouvelles_factures_synthetiques/`.

Données et supports originaux, poids, caches, environnements, checkpoints et secrets exclus de Git. Aucun commit ni push.

<!-- TP7_EVALUATION_SECONDAIRE_DEBUT -->
## Évaluation secondaire — formats normalisés
Cette évaluation complémentaire réutilise uniquement les sorties brutes existantes. Les mêmes règles sont appliquées aux deux modèles et aux références : retrait des seules balises Markdown englobantes, dates JJ/MM/AAAA vers AAAA-MM-JJ, chaînes purement numériques vers nombres (virgule décimale et espaces de milliers acceptés).

| Métrique secondaire | Avant (%) | Après (%) | Gain (points) |
|---|---:|---:|---:|
| JSON valide | 93.33 | 100.00 | +6.67 |
| Champs exacts | 89.92 | 98.89 | +8.97 |
| Facture exacte | 26.67 | 80.00 | +53.33 |

Les 2/30 JSON encore non exploitables avant adaptation et 0/30 après restent des échecs au dénominateur de 30. Aucun JSON mal formé n'est réparé, aucun montant arrondi ou recalculé, aucun nom, accent ni ordre d'article corrigé. `0.2` reste différent de `20`, et `20%` reste une chaîne. Le score par champ reste la moyenne des rapports entre feuilles identiques et union des feuilles attendues/prédites.

Cette lecture distingue les écarts de format des erreurs de contenu ; elle ne remplace pas l'évaluation stricte, conservée intégralement. Aucun entraînement ni nouvel appel au modèle.
<!-- TP7_EVALUATION_SECONDAIRE_FIN -->
