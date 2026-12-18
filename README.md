# Student Dropout MLOps

**Yves Christian Nonguierma — AEC en intelligence artificielle, Cégep de Sainte-Foy**  
Projet intégrateur : préparation d'une solution d'IA pour la mise en production.

## 1. Objectif et périmètre

Prototype pédagogique de classification binaire du décrochage étudiant et de démonstration d'un cycle de vie MLOps : extraction, préparation, entraînement, versionnage, service REST, tests, observabilité, détection de dérive, réentraînement et rollback.

La classe `1` correspond à `Dropout`; la classe `0` regroupe `Graduate` et `Enrolled`. La classe 0 ne signifie donc pas nécessairement une réussite académique finale. Les variables incluent les résultats des deux semestres : le modèle ne convient pas à une prédiction dès l'inscription. L'absence de dates individuelles de décrochage empêche également de garantir une prédiction prospective à la fin de la première année.

Ce prototype n'est pas destiné à des décisions réelles concernant des étudiants. Les biais, la validité temporelle et la généralisation à d'autres établissements restent à étudier. Utiliser uniquement les données publiques de démonstration.

## 2. Données et préparation

Source : Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. (2021). *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.

- DOI : https://doi.org/10.24432/C5MC89
- Dataset : https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Licence : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Données statiques d'un établissement portugais. Transformations : nettoyage des noms de colonnes, recodage binaire de la cible et création de trois caractéristiques (taux d'approbation de chaque semestre et différence entre les notes semestrielles).

| Indicateur | Valeur |
|---|---:|
| Étudiants | 4 424 |
| Variables d'entrée brutes | 36 |
| Décrocheurs (1) | 1 421 |
| Non-décrocheurs observés (0) | 3 003 |
| Valeurs manquantes et doublons dans les données brutes | 0 |
| Train / Validation / Test | 2 654 / 885 / 885 |

Le split stratifié utilise la graine 42. Les transformations incluent imputation, standardisation et encodage catégoriel One-Hot, ajustés uniquement sur Train. Les trois caractéristiques dérivées sont calculées dans le pipeline du modèle. Les taux d'approbation indéfinis (dénominateur nul) sont imputés.

SHA-256 du CSV officiel utilisé : `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`.

Le jeu de données compte 4 424 observations issues d'un seul établissement ; la généralisation à d'autres établissements reste à évaluer.

## 3. Architecture

```mermaid
flowchart LR
    UCI[UCI] --> I[Extraction et validation]
    I --> P[Preparation et split]
    P --> T[Entrainement sklearn]
    T --> M[MLflow Registry]
    M --> A[FastAPI]
    A --> L[Logs JSON]
    L --> E[Evidently]
    P --> E
    A --> PR[Prometheus]
    PR --> G[Grafana]
    Git[Git et DVC] -. Versionnage .-> I
    Git -. Code .-> T
```

Python 3.12, Pandas, scikit-learn, MLflow avec SQLite, Git/DVC, FastAPI, Docker Compose, Prometheus, Grafana, Evidently, Ruff, Pytest et GitHub Actions.

## 4. Installation et démarrage (Windows PowerShell)

Prérequis : Python 3.12, Git, Docker Desktop avec Docker Compose et accès HTTPS à la source UCI. Depuis la racine du projet, sur une **nouvelle installation** :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
# Modifier le mot de passe Grafana dans .env avant de démarrer les services.
```

Choisir **une seule** des deux options suivantes pour initialiser un registre MLflow neuf.

### Option A — Démarrer avec les modèles historiques, sans réentraînement

```powershell
python scripts/install.py --pretrained
```

L'archive `pretrained/models.zip` contient les deux artefacts historiques distincts (V1 et V2), leurs paramètres et leurs métriques. Le lanceur démarre MLflow, vérifie les empreintes SHA-256, télécharge le CSV UCI et recrée les splits. Il charge les modèles existants et recalcule leurs métriques Validation et Test avant de les enregistrer dans le nouveau registre. Aucun ajustement de modèle n'est effectué. Les deux versions sont importées dans l'ordre V1 puis V2 et V2 est promue sous l'alias `champion`. Les identifiants des runs initiaux sont conservés comme tags de provenance ; les runs importés ont de nouveaux identifiants. Les modèles et leurs métriques sont conservés, mais l'intégralité de l'historique MLflow n'est pas restaurée. Le rapport d'import est généré dans `reports/pretrained_import.json`.

### Option B — Reproduire l'entraînement complet

```powershell
python scripts/install.py --train
```

Le pipeline exécute l'extraction, la préparation, six essais (trois régressions logistiques, trois Random Forest), la sélection par F1 sur Validation, l'évaluation sur Test et la promotion du gagnant. La configuration actuelle correspond à la campagne historique V2. Sur un registre neuf, le modèle nouvellement entraîné est enregistré comme version 1 : le numéro est propre au registre. La comparaison automatique avec `reports/model_v2/metrics.json` vérifie le SHA-256 des données, la famille choisie, les hyperparamètres des deux finalistes et leurs métriques Validation/Test (tolérance absolue de 10⁻⁸). Les éventuels écarts sont signalés dans `reports/reproducibility.json` ; la démonstration reste accessible. Pour refaire la comparaison sans réentraîner : `python -m src.reproducibility`.

Les deux options démarrent ensuite les quatre services et l'interface HTML et affichent leurs URL dans le terminal. Laisser le terminal ouvert pour la démonstration. Si la source UCI est indisponible, fournir le CSV officiel via `--csv "C:\chemin\data.csv"` à la commande d'installation choisie. Un téléchargement UCI reste donc nécessaire pour les profils Test et la vérification des métriques, même avec les modèles préentraînés. Ne charger que les modèles de confiance fournis dans ce dépôt.

En cas de conflit de ports, arrêter les conteneurs du projet de test ou l'ancienne démonstration avant d'initialiser le nouveau clone. Ne pas supprimer le registre historique. L'option A est réservée à un registre sans versions ; pour un registre existant, utiliser le lanceur de redémarrage ci-dessous.

Pour une installation existante dont le champion est déjà enregistré, ne pas relancer l'entraînement simplement pour démarrer l'application :

```powershell
docker compose up -d --build --wait
```

Pour redémarrer automatiquement **l'installation existante** (par exemple après le redémarrage de Windows), avec Python 3.12 disponible :

```powershell
python scripts/start_services.py
```

Ce lanceur démarre Docker Desktop sous Windows si son moteur est arrêté, attend les quatre services, vérifie la version active via FastAPI et lance l'interface HTML sur le port 8766 si elle n'est pas déjà disponible. Les cinq adresses Web sont affichées dans le terminal. Il utilise le Python de `.venv` pour la démonstration s'il existe. Laisser le terminal ouvert ; Ctrl+C arrête uniquement la démonstration nouvelle, pas les conteneurs Docker. Si la démonstration était déjà en cours, le lanceur affiche les liens et termine sans démarrer une deuxième instance.

Le lanceur ne télécharge pas de nouvelles sources, ne fait pas de `git pull`, ne réinstalle pas les dépendances et ne réentraîne pas le modèle. Les données Test et le registre MLflow doivent déjà avoir été créés lors de l'installation initiale. En cas de premier lancement sur un clone vierge, suivre les commandes précédentes. Si Docker Desktop n'est pas installé à son emplacement habituel, le démarrer manuellement. Si Docker répond à `docker version` mais que la détection préalable du lanceur pose problème, utiliser `python scripts/start_services.py --skip-docker-check` : Docker Compose vérifie alors directement la connexion au moteur.

## 5. Services et utilisation

| Service | URL locale | Rôle |
|---|---|---|
| MLflow | http://localhost:5000 | Expériences, hyperparamètres, métriques et registre des modèles |
| FastAPI / Swagger | http://localhost:8000/docs | Service REST de prédiction |
| Prometheus | http://localhost:9090 | Collecte et stockage des métriques |
| Grafana | http://localhost:3000 | Tableaux de bord provisionnés |

L'API expose `GET /health`, `GET /schema`, `POST /predict` et `GET /metrics`. `/schema` indique les 36 variables numériques ou codes catégoriels attendus. `/predict` retourne la classe, le score de décrochage, la version du modèle et l'identifiant de la requête. Le seuil de décision est 0,5; le score n'a pas fait l'objet d'une validation de calibration.

```powershell
Invoke-RestMethod http://localhost:8000/health
python -m src.replay --limit 100
docker compose logs --tail 20 api
```

Le replay soumet un lot étiqueté issu du Test et calcule les performances du modèle effectivement servi. Il ne constitue pas une évaluation sur une population réelle et indépendante de production. Les métriques exposées à Prometheus incluent la disponibilité, les requêtes, les erreurs, la latence, le CPU, la mémoire, les distributions des sorties, la version active et les performances sur lot étiqueté. Les distributions d'entrée sont analysées dans Evidently. Les logs JSON sont consultables avec Docker Compose et corrélables par `request_id`.

Les ports sont liés à l'interface locale. Les prédictions détaillées (`reports/predictions.jsonl`), les données et la base MLflow restent locales. Seule l'archive contrôlée des deux modèles historiques est publiée dans Git.

### Interface HTML de démonstration (mode utilisateur)

Après avoir exécuté l'une des deux options d'installation de la section 4, vérifier que l'API est disponible. Depuis la racine du projet, avec `.venv` activé :

```powershell
python scripts/student_demo.py
```

Ouvrir **http://localhost:8766** dans le navigateur. Le serveur de démonstration est limité à la machine locale et ne nécessite aucune dépendance supplémentaire. L'API FastAPI doit rester en cours d'exécution sur le port 8000.

- À chaque ouverture, un profil réel du jeu Test est tiré aléatoirement pour chacune des deux classes : 0 (Graduate/Enrolled) et 1 (Dropout). Les boutons permettent de passer d'un profil à l'autre ; **Profil aléatoire** tire un autre exemple de la classe active, si disponible.
- Modifier jusqu'à neuf paramètres (âge, frais, bourse et résultats scolaires). Les 27 autres variables restent celles du profil sélectionné.
- Cliquer sur **Prédire le risque de décrochage** : les 36 variables sont envoyées au véritable endpoint `POST /predict`. Le score, la classe et la version sont issus du modèle actif ; la requête alimente les logs et les métriques Prometheus/Grafana.
- Pour un profil modifié, la classe réelle est inconnue ; la comparaison avec l'étiquette historique n'est affichée que si le profil est inchangé.
- Arrêter l'interface avec Ctrl+C. Après un nouveau pipeline qui régénère les données, relancer le serveur pour actualiser les profils.

L'interface utilise les données publiques de démonstration dans `data/processed/test.csv`, générées lors de l'installation. Il ne faut pas publier les données individuelles. En cas d'API indisponible, vérifier `docker compose ps` et `Invoke-RestMethod http://localhost:8000/health`. Si le fichier Test est absent, terminer l'installation de la section 4. Si le port 8766 est occupé, arrêter l'ancienne instance de démonstration.

## 6. Résultats validés localement (16 décembre 2026)

Deux campagnes de six configurations chacune ont été réalisées. Les modèles retenus sont deux Random Forest à 150 arbres. La V2 limite la profondeur à 15 et fixe `min_samples_leaf=2`, contre une profondeur illimitée et une observation par feuille pour la V1.

| Métrique | Random Forest V1 | Random Forest V2 |
|---|---:|---:|
| F1 Train | 100,00 % | 90,27 % |
| F1 Validation | 81,85 % | 82,18 % |
| Écart F1 Train–Validation | 18,15 pts | 8,10 pts |
| Accuracy Test | 88,93 % | 89,15 % |
| Précision Test | 87,50 % | 87,90 % |
| Rappel Test | 76,41 % | 76,76 % |
| F1 Test | 81,58 % | 81,95 % |
| ROC-AUC Test | 93,52 % | 93,73 % |
| F1 via API (replay de 100 observations) | 83,58 % | 84,85 % |

Le choix repose sur le F1 de Validation; le Test a été réutilisé pour la comparaison descriptive des deux campagnes. L'écart Train–Validation a diminué d'environ 55,4 % en valeur relative, tandis que les gains de performance restent modestes et leur significativité n'a pas été établie. La V2 est le champion local validé. Une reconstruction Docker a conservé le registre et le champion.

Rapports historiques : `reports/model_v1/`, `reports/model_v2/` et `reports/rollback/`.

## 7. Data Drift et maintien

```powershell
python -m src.drift --predictions reports/predictions.jsonl
python -m src.drift
Invoke-Item reports/drift.html
```

La première commande compare les requêtes enregistrées à Train. La seconde simule une baisse de quatre points des notes moyennes des deux semestres, bornée à zéro. Les rapports HTML et JSON sont générés dans `reports/`; chaque exécution écrase les rapports de dérive courants. Les dossiers historiques permettent de conserver les scénarios validés.

| Scénario validé | Variables avec dérive | Dérive globale |
|---|---:|---|
| Train / Test original | 0/36 (0 %) | Non |
| Train / Test modifié | 2/36 (5,56 %) | Oui |
| Train / 228 requêtes API de démonstration | 19/36 (52,78 %) | Oui |

Seuil global : 5 % des variables, soit au moins deux variables sur 36. Les critères statistiques par variable dépendent de la configuration Evidently, du type et de la taille des échantillons. Un événement `WARNING` est émis lorsqu'une dérive est détectée lors de l'exécution du module; aucune exécution périodique n'a été mise en place.

Le test de robustesse sur V1 compare les mêmes 885 observations avant et après perturbation : F1 de 81,58 à 82,42 %, précision de 87,50 à 83,15 %, rappel de 76,41 à 81,69 %, ROC-AUC de 93,52 à 92,49 %. Les classes historiques ont été conservées pour isoler la perturbation des entrées. Cela ne démontre pas une dérive de performance réelle en production. Les requêtes de démonstration ne sont pas nécessairement représentatives.

En cas d'alerte, vérifier les données, les variables affectées et les performances sur des observations nouvellement étiquetées avant de décider d'un réentraînement. Aucun réentraînement automatique n'est déclenché par l'alerte.

## 8. Réentraînement, promotion et rollback

Les hyperparamètres sont regroupés en tête de `src/training.py`. Pour entraîner une version candidate sur les données existantes :

```powershell
python -m src.training
```

Pour rafraîchir les données et réexécuter le pipeline sans promotion :

```powershell
python -m src.pipeline --refresh
```

La source étant statique, le rafraîchissement peut ne rien changer. Sauvegarder les rapports existants avant toute nouvelle campagne. Comparer les métriques de Validation dans MLflow, vérifier la qualité et la version des données, puis choisir explicitement la version `READY` à promouvoir.

Exemple historique de promotion V2 et rollback V1 (adapter les numéros au registre actuel) :

```powershell
python -m src.registry 2
docker compose restart api
docker compose up -d --wait api
Invoke-RestMethod http://localhost:8000/health
# Rollback
python -m src.registry 1
docker compose restart api
docker compose up -d --wait api
Invoke-RestMethod http://localhost:8000/health
python -m src.replay --limit 100
```

Le rollback local vers V1 a reproduit les cinq métriques du premier replay. La V2 a ensuite été restaurée et vérifiée par FastAPI et Prometheus. Le changement de modèle nécessite un redémarrage de l'API; il n'est pas sans interruption.

## 9. Versionnage et reproductibilité

- Git : code, configurations, documentation et métadonnées DVC.
- DVC : suivi du CSV brut (`data/raw/data.csv.dvc`). Le cache est local; aucun remote DVC n'a été configuré.
- MLflow : paramètres, métriques, artefacts et versions des modèles. Le manifeste SHA-256 relie les expériences aux données. Les expériences initiales précèdent le premier commit Git; la traçabilité du commit ne peut pas être reconstituée rétroactivement.

```powershell
Get-FileHash data/raw/data.csv -Algorithm SHA256
dvc status
```

Sur une installation neuve, `scripts/version_data.ps1` permet d'initialiser/actualiser le suivi DVC. Les données originales sont récupérables depuis UCI et leur empreinte peut être vérifiée. Un ancien état n'est restaurable par `dvc checkout` que si son contenu existe dans le cache ou dans un remote accessible.

Notebook d'exploration : `notebooks/01_exploration.ipynb`. Sélectionner le noyau Python 3.12 de l'environnement `.venv`.

## 10. Tests et CI/CD

```powershell
python -m ruff check .
python -m pytest --cov=src --cov-report=term-missing --cov-report=html -q
Invoke-Item htmlcov/index.html
```

Bilan local final du 16 décembre 2026 : 15 tests réussis, aucune violation Ruff, 362 lignes couvertes sur 449 (80,62 %). Les avertissements concernent des dépréciations de dépendances. `pipeline.py` et `replay.py` ne sont pas couverts par la suite Pytest locale ; leur exécution complète est vérifiée par le workflow GitHub Actions.

Le workflow `.github/workflows/ci-cd.yml` est déclenché sur push vers `main` et pull request ciblant `main` : installation des dépendances, lint, tests et couverture (seuil CI choisi de 50 %), construction Docker, pipeline ML complet, démarrage des services, healthcheck, replay, simulation de dérive et export des rapports/logs. Le runner hébergé par GitHub sert d'environnement de test éphémère. Les conteneurs et volumes de cet environnement sont supprimés en fin d'exécution.

**Première exécution validée le 16 décembre 2026** (commit `c721518`, durée totale 6 min 19 s) :

| Indicateur | Résultat GitHub Actions |
|---|---:|
| Tests Pytest | 15/15 |
| Couverture des lignes | 358/449 (79,73 %) |
| Seuil CI | 50 % |
| F1 Test du Random Forest | 81,95 % |
| Accuracy Test | 89,15 % |
| ROC-AUC Test | 93,73 % |
| Rejeu API | 30 observations |
| Dérive simulée | 2/36 variables (5,56 %) |

Les métriques Test du Random Forest et la matrice de confusion sont identiques à celles de la V2 locale, de même que le SHA-256 du CSV. Le modèle est enregistré comme version 1 dans le registre MLflow neuf de GitHub. Le F1 de 92,31 % sur le lot de 30 observations est descriptif et ne remplace pas l'évaluation sur les 885 observations Test. Les preuves sont téléchargeables dans les artefacts `test-reports` et `service-logs` de cette exécution.

Le workflow a ensuite été simplifié : suppression du job de déploiement persistant facultatif, actualisation des actions GitHub vers des versions ciblant Node.js 24, permissions de lecture du dépôt et sélection explicite des rapports exportés. La deuxième exécution, commit `23c6307`, est également terminée avec succès (16 décembre 2026).

Le workflow vérifie également la comparaison avec la campagne historique V2 en mode entraînement et, dans un job séparé, l'import des modèles préentraînés sur un registre neuf, leur service par l'API et le rollback V2 → V1 → V2.

**Périmètre final :** déploiement automatique en environnement de test GitHub ; déploiement local reproductible par Docker Compose. La mise à jour des services locaux reste manuelle, notamment la promotion et le redémarrage de l'API. Aucun runner auto-hébergé n'est requis par cette architecture. Aucun service de production permanent n'est hébergé par GitHub Actions.

## 11. Publication et arrêt

Le dépôt GitHub privé a été créé et le premier commit a été publié. Dépôt : https://github.com/NongChris39/student-dropout-mlops. Pour les mises à jour, vérifier les modifications et ajouter explicitement les fichiers voulus avant commit et push. Le script `scripts/publish.ps1` est disponible pour la publication initiale ; vérifier son contenu avant exécution. Ne publier ni secrets, ni journaux de prédictions détaillés, ni cache DVC, ni base MLflow locale.

```powershell
git status --short
git ls-files --others --exclude-standard
git check-ignore .env mlflow/tracking.db data/raw/data.csv reports/predictions.jsonl data/processed/train.csv
```

Pour arrêter les services locaux :

```powershell
docker compose down
```

Ne pas utiliser `docker compose down -v` sur l'environnement local à préserver. Le registre MLflow est conservé dans le dossier `mlflow/`; les volumes Grafana et Prometheus conservent leurs données.

## 12. Organisation du projet

- **Code source et configurations** : `src/`, `tests/`, `scripts/`, `monitoring/`, `notebooks/`, `.github/workflows/` et fichiers Docker.
- **Modèles préentraînés** : `pretrained/models.zip` et son empreinte SHA-256.
- **Documentation** : `README.md`, instructions d'installation, de configuration, de démarrage et de démonstration.
- **Présentation** : PowerPoint (.pptx).

Les résultats expérimentaux, matrices de confusion et rapports de validation sont disponibles dans `reports/`. La présentation est fournie séparément. Les dossiers historiques conservent les résultats validés ; les fichiers courants générés par le pipeline et Evidently sont recréés localement et ignorés par Git.
