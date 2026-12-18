# Student Dropout MLOps

**Yves Christian Nonguierma — AEC en intelligence artificielle, Cégep de Sainte-Foy**  
Projet intégrateur : préparation d'une solution d'IA pour la mise en production.

## 1. Objectif et périmètre

Prototype pédagogique de classification binaire du décrochage étudiant et de démonstration d'un cycle de vie MLOps : extraction, préparation, entraînement, versionnage, service REST, tests, observabilité, détection de dérive, réentraînement et rollback.

La classe `1` correspond à `Dropout`; la classe `0` regroupe `Graduate` et `Enrolled`. La classe 0 ne signifie donc pas nécessairement une réussite académique finale. Les variables incluent les résultats des deux semestres : le modèle ne convient pas à une prédiction dès l'inscription. L'absence de dates individuelles de décrochage empêche également de garantir une prédiction prospective à la fin de la première année.

Ce prototype n'est pas destiné à des décisions réelles concernant des étudiants. Les biais, la validité temporelle et la généralisation à d'autres établissements restent à étudier. Utiliser uniquement les données publiques de démonstration.

## 2. Données et préparation

Source : Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository.

- DOI : https://doi.org/10.24432/C5MC89
- Dataset : https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
- Licence : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Données statiques d'un établissement portugais. Transformations : nettoyage des noms de colonnes, recodage binaire de la cible et, pour la configuration actuelle (V2), création de trois caractéristiques (taux d'approbation de chaque semestre et différence entre les notes semestrielles).

| Indicateur | Valeur |
|---|---:|
| Étudiants | 4 424 |
| Variables d'entrée brutes | 36 |
| Décrocheurs (1) | 1 421 |
| Non-décrocheurs observés (0) | 3 003 |
| Valeurs manquantes et doublons dans les données brutes | 0 |
| Train / Validation / Test | 2 654 / 885 / 885 |

Le split stratifié utilise la graine 42. Les transformations incluent imputation, standardisation et encodage catégoriel One-Hot, ajustés uniquement sur Train. Les trois caractéristiques dérivées de la V2 sont calculées dans le pipeline du modèle. Les taux d'approbation indéfinis (dénominateur nul) sont imputés.

SHA-256 du CSV officiel utilisé : `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`.

Le jeu de données compte 4 424 observations issues d'un seul établissement ; la généralisation à d'autres établissements reste à évaluer.

## 3. Architecture

```mermaid
flowchart LR
    UCI[UCI] --> I[Extraction et validation]
    I --> P[Preparation et split]
    P --> T[Entrainement sklearn]
    B[Modeles preentraines V1/V2] --> V[Import et verification]
    P --> V
    T --> M[MLflow Registry]
    V --> M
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

## 4. Installation et démarrage

### 4.1 Prérequis et clonage

- Python **3.12** (64 bits), Git et Docker avec Docker Compose v2 (conteneurs Linux). Docker Desktop convient sous Windows et macOS ; sous Linux, Docker Engine avec le plugin Compose convient également.
- Accès Internet pour les dépendances Python, les images Docker et les données UCI.
- Accès autorisé au dépôt GitHub privé (invitation acceptée sur son propre compte GitHub).

Ouvrir un terminal (PowerShell sous Windows, Bash ou Zsh sous Linux/macOS) et se placer dans le dossier qui accueillera le projet :

```shell
git clone https://github.com/NongChris39/student-dropout-mlops.git
cd student-dropout-mlops
```

Sur un clone déjà téléchargé, se placer directement à sa racine (celle qui contient `docker-compose.yml`). Démarrer Docker (Docker Desktop ou le moteur Docker sous Linux) et attendre qu'il soit disponible :

```shell
docker version
docker compose version
docker compose ls
```

Si une autre installation de ce projet tourne, arrêter ses conteneurs depuis son propre dossier avec `docker compose stop` et arrêter son interface HTML (Ctrl+C). Les ports 5000, 8000, 9090, 3000 et 8766 doivent être libres. Pour tester les deux modes indépendamment, utiliser deux clones dans des dossiers de noms distincts, et ne pas les démarrer simultanément.

### 4.2 Environnement Python et configuration

À la racine du clone neuf, créer et activer un environnement Python 3.12 selon le système utilisé.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

Si PowerShell refuse l'activation de l'environnement en raison de sa politique de scripts, et si la politique de la machine l'autorise, exécuter `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, puis réessayer l'activation. Cette modification ne concerne que la session PowerShell en cours.

**Linux / macOS (Bash ou Zsh)**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
cp .env.example .env
```

**Tous les systèmes**

```shell
python --version
python -m pip install -r requirements.txt
python -m pip check
docker compose config --quiet
```

La commande `python --version` doit afficher Python 3.12.x et `pip check` ne doit signaler aucun conflit. Avant le premier démarrage de Grafana, modifier `GRAFANA_PASSWORD` dans le fichier local `.env` (utilisateur par défaut : `admin`). Ne pas publier `.env`. L'installation des dépendances et la première construction Docker peuvent prendre quelques minutes.

Les commandes Python et Docker des sections suivantes s'exécutent dans l'environnement activé, quel que soit le système. Les scénarios ont été validés sous Windows et dans GitHub Actions sous Linux ; macOS n'a pas fait l'objet d'un test spécifique.

### 4.3 Choisir un mode d'installation

**Choisir une seule option par clone neuf.** Les deux options démarrent les quatre services Docker et l'interface utilisateur HTML.

| Mode | Commande | Résultat sur un registre MLflow vierge |
|---|---|---|
| A — Modèles historiques, recommandé pour tester rapidement | `python scripts/install.py --pretrained` | V1 et V2 importées ; champion V2 |
| B — Entraînement complet | `python scripts/install.py --train` | Six configurations entraînées ; modèle gagnant enregistré en version 1 |

#### Option A — Tester les modèles préentraînés

```shell
python scripts/install.py --pretrained
```

L'archive `pretrained/models.zip` contient les deux modèles historiques distincts ainsi que leurs paramètres, métriques et empreintes SHA-256. Le script démarre MLflow, vérifie les empreintes, récupère le CSV UCI et recrée les splits. Il recalcule les métriques Validation et Test des deux modèles sans réentraînement, les compare aux valeurs historiques (tolérance absolue de 10⁻⁸), importe V1 et V2, puis attribue l'alias `champion` à V2. Les nouveaux runs conservent les identifiants d'origine en tags de provenance ; l'intégralité de l'ancien historique MLflow n'est pas restaurée.

Résultat : `reports/pretrained_import.json` (deux modèles importés et champion `2`). L'import est réservé à un registre sans versions. Cette option permet également de tester directement le rollback (section 8).

#### Option B — Reproduire l'entraînement complet

```shell
python scripts/install.py --train
```

Le script exécute le pipeline complet : extraction, préparation, six essais (trois régressions logistiques et trois Random Forest), sélection par F1 sur Validation, évaluation sur Test et promotion du gagnant. La configuration actuelle correspond à la campagne historique V2. Sur un registre neuf, le gagnant est enregistré en version 1 : le numéro de registre est local, indépendamment de la configuration historique.

La comparaison automatique avec `reports/model_v2/metrics.json` contrôle l'empreinte des données, la famille retenue, les hyperparamètres des deux finalistes et leurs métriques Validation/Test (tolérance absolue de 10⁻⁸). Le résultat attendu est `Reproductibilite : VALIDEE` et `match: true` dans `reports/reproducibility.json`. Un écart est signalé, sans bloquer la démonstration locale ; dans ce cas, consulter le rapport avant de conclure à la reproductibilité. La CI exige que cette comparaison réussisse.

Pour refaire uniquement la comparaison après l'entraînement :

```shell
python -m src.reproducibility
```

Si le téléchargement UCI est indisponible, récupérer le CSV officiel et ajouter `--csv "chemin/vers/data.csv"` à la commande d'installation choisie. Les données sont nécessaires même en mode préentraîné pour vérifier les performances et fournir les exemples Test à l'interface. Ne charger que les modèles de confiance fournis dans ce dépôt.

### 4.4 Après l'installation

Le terminal affiche les cinq URL locales. Laisser ce terminal ouvert pour maintenir l'interface HTML. Ouvrir un **deuxième terminal** à la racine du même projet et activer son environnement avec la commande correspondant au système (section 4.2) :

```shell
docker compose ps
python -c "import requests; print(requests.get('http://localhost:8000/health', timeout=10).json())"
```

Résultat attendu : `status = ok`, `model_version = 2` avec l'option A, ou `model_version = 1` avec l'option B sur un registre neuf. Les quatre conteneurs doivent être démarrés. Dans MLflow (http://localhost:5000), ouvrir **Models → student-dropout** pour consulter les versions et l'alias `champion`.

Pour consulter le rapport de l'installation choisie dans ce deuxième terminal :

```shell
# Option A : import des modèles historiques
python -c "from pathlib import Path; print(Path('reports/pretrained_import.json').read_text(encoding='utf-8'))"
# Option B : comparaison après réentraînement (exécuter seulement avec cette option)
python -c "from pathlib import Path; print(Path('reports/reproducibility.json').read_text(encoding='utf-8'))"
```

Vérifier ensuite la prédiction et les métriques à la section 5.

### 4.5 Redémarrer une installation existante

Ne pas exécuter de nouveau `install.py` pour un simple redémarrage. Depuis la racine du projet, avec l'environnement Python activé (section 4.2) :

```shell
python scripts/start_services.py
```

Ce lanceur démarre Docker Desktop sous Windows si nécessaire, attend les quatre services et lance l'interface HTML si elle n'est pas déjà disponible. Il ne réinstalle pas les dépendances, ne réentraîne pas de modèle et ne réalise pas de `git pull`. Les fichiers Test et le registre MLflow doivent déjà exister. Ctrl+C arrête la nouvelle instance de l'interface, mais laisse les conteneurs actifs.

Si le démarrage automatique de Docker Desktop échoue, l'ouvrir manuellement. Sous Linux ou macOS, démarrer Docker manuellement si le moteur est arrêté. Si `docker version` répond mais que la détection du lanceur pose problème, utiliser `python scripts/start_services.py --skip-docker-check` (ou ajouter `--skip-docker-check` à la commande d'installation). En cas d'erreur, consulter `docker compose ps -a` et `docker compose logs --tail 50`.

## 5. Services, prédictions et monitoring

| Service | URL locale | Rôle |
|---|---|---|
| Interface utilisateur | http://localhost:8766 | Démonstration de la prédiction |
| MLflow | http://localhost:5000 | Expériences, hyperparamètres, métriques et registre des modèles |
| FastAPI / Swagger | http://localhost:8000/docs | Service REST de prédiction |
| Prometheus | http://localhost:9090 | Collecte et stockage des métriques |
| Grafana | http://localhost:3000 | Visualisation des métriques |

### 5.1 Interface HTML de démonstration

L'interface est **déjà démarrée** par `install.py` et `start_services.py`. Ouvrir http://localhost:8766 :

- Choisir un profil réel du jeu Test : non-décrocheur observé (0, Graduate/Enrolled) ou décrocheur (1, Dropout). À chaque ouverture, les profils sont tirés aléatoirement dans chacune des deux classes.
- Le bouton **Profil aléatoire** permet de charger un autre exemple de la classe active.
- Modifier les paramètres affichés si souhaité. Les autres variables restent celles du profil sélectionné.
- Cliquer sur **Prédire le risque de décrochage**. Les 36 variables sont envoyées à `POST /predict` ; le résultat provient du modèle réellement actif dans FastAPI et alimente les logs et métriques.
- La comparaison avec l'étiquette réelle est affichée seulement pour un profil inchangé. Pour un profil modifié, il s'agit d'une simulation.

Pour relancer uniquement l'interface après son arrêt, avec FastAPI en cours d'exécution :

```shell
python scripts/student_demo.py
```

Ne pas lancer une deuxième instance sur le port 8766. Les exemples proviennent de `data/processed/test.csv`. Ils sont actualisés en redémarrant le serveur de démonstration après une nouvelle préparation des données.

### 5.2 Vérifier directement l'API

Exécuter dans le deuxième terminal, à la racine du projet et avec l'environnement `.venv` activé :

```shell
python -c "import requests; print(requests.get('http://localhost:8000/health', timeout=10).json())"
python -c "import requests; print(requests.get('http://localhost:8000/schema', timeout=10).json())"
python -c "import requests, pandas as pd; d=pd.read_csv('data/processed/test.csv'); r=requests.post('http://localhost:8000/predict', json=d.drop(columns='Target').iloc[0].to_dict(), timeout=20); r.raise_for_status(); print(r.json())"
```

Le résultat contient `prediction` (0 ou 1), `probability` (score de décrochage de 0 à 1), `model_version` et `request_id`. Le seuil de décision est 0,5 ; le score n'a pas fait l'objet d'une validation de calibration. Une prédiction individuelle peut être incorrecte, même si le service fonctionne.

Tester aussi le rejet d'un schéma incomplet :

```shell
python -c "import requests; r=requests.post('http://localhost:8000/predict', json={'age': -5}, timeout=20); print(r.status_code, r.json()); assert r.status_code == 422"
```

Résultat attendu : HTTP 422. Les logs structurés et le dernier enregistrement de prédiction sont consultables avec :

```shell
docker compose logs --tail 20 api
python -c "from pathlib import Path; print(Path('reports/predictions.jsonl').read_text(encoding='utf-8').splitlines()[-1])"
```

### 5.3 Alimenter Prometheus et Grafana

Après une installation neuve, les métriques de prédiction ou de performance peuvent afficher **No data** tant qu'aucune prédiction ou aucun replay étiqueté n'a été exécuté. Vérifier d'abord http://localhost:9090/targets : le job `student-api` (cible `api:8000`) doit être UP.

Exécuter le replay de 100 observations Test pour calculer les performances du modèle effectivement servi et générer du trafic :

```shell
python -m src.replay --limit 100
python -c "from pathlib import Path; print(Path('reports/production_metrics.json').read_text(encoding='utf-8'))"
```

Attendre la fin du replay puis environ 10 à 20 secondes (intervalle de collecte de 10 s). Ce replay sur un lot étiqueté n'est pas une évaluation indépendante sur une population réelle de production.

Dans [Prometheus](http://localhost:9090/query), exécuter les expressions suivantes :

| Expression PromQL | Résultat attendu |
|---|---|
| `up{job="student-api"}` | 1 (cible joignable) |
| `model_active_version` | Série avec le label `version` du modèle actif et valeur 1 |
| `api_requests_total` | Compteurs de requêtes HTTP |
| `model_predictions_total` | Compteurs de classes prédites, par version |
| `model_probability_count` | Nombre de scores observés |
| `model_labelled_performance` | Accuracy, précision, rappel, F1 et ROC-AUC après replay |

Les métriques brutes sont aussi exposées sur [FastAPI /metrics](http://localhost:8000/metrics). Dans Grafana, se connecter avec les identifiants définis dans `.env`, ouvrir **Dashboards → Student Dropout — Monitoring**, sélectionner une période récente (par exemple Last 15 minutes) et actualiser le tableau de bord. Les panneaux affichent la disponibilité, le trafic, les erreurs, la latence, le CPU, la mémoire, les classes prédites, les scores, la version et les performances sur lot étiqueté.

Les compteurs du processus API repartent de zéro après son redémarrage. Rejouer un lot après chaque changement de version pour actualiser les métriques étiquetées de la version active. Prometheus conserve son historique dans son volume Docker. Les distributions d'entrée sont analysées séparément par Evidently (section 7).

Les ports sont liés à l'interface locale. Les prédictions détaillées (`reports/predictions.jsonl`), les données individuelles et la base MLflow restent locales. Seule l'archive contrôlée des deux modèles historiques est publiée dans Git.

## 6. Résultats validés localement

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

### Tester la dérive simulée

```shell
python -m src.drift
python -c "from pathlib import Path; print(Path('reports/drift_summary.json').read_text(encoding='utf-8'))"
python -c "import webbrowser; from pathlib import Path; webbrowser.open(Path('reports/drift.html').resolve().as_uri())"
```

La commande simule une baisse de quatre points des notes moyennes des deux semestres, bornée à zéro. Sur les données historiques, le résultat attendu est `dataset_drift: true` et 2 variables sur 36 en dérive (5,56 %).

### Analyser les entrées effectivement servies

Après avoir généré des prédictions (section 5.3) :

```shell
python -m src.drift --predictions reports/predictions.jsonl
python -c "from pathlib import Path; print(Path('reports/drift_summary.json').read_text(encoding='utf-8'))"
python -c "import webbrowser; from pathlib import Path; webbrowser.open(Path('reports/drift.html').resolve().as_uri())"
```

Ce rapport compare les requêtes enregistrées à Train ; les résultats dépendent des profils transmis. Les rapports HTML et JSON sont générés dans `reports/` et chaque exécution remplace les rapports de dérive courants. Les dossiers historiques conservent les différents scénarios validés.

| Scénario validé | Variables avec dérive | Dérive globale |
|---|---:|---|
| Train / Test original | 0/36 (0 %) | Non |
| Train / Test modifié | 2/36 (5,56 %) | Oui |
| Train / 228 requêtes API de démonstration | 19/36 (52,78 %) | Oui |

Seuil global : 5 % des variables, soit au moins deux variables sur 36. Les critères statistiques par variable dépendent de la configuration Evidently, du type et de la taille des échantillons. Un événement `WARNING` est émis lorsqu'une dérive est détectée lors de l'exécution du module; aucune exécution périodique n'a été mise en place.

Le test de robustesse sur V1 compare les mêmes 885 observations avant et après perturbation : F1 de 81,58 à 82,42 %, précision de 87,50 à 83,15 %, rappel de 76,41 à 81,69 %, ROC-AUC de 93,52 à 92,49 %. Les classes historiques ont été conservées pour isoler la perturbation des entrées. Cela ne démontre pas une dérive de performance réelle en production. Les requêtes de démonstration ne sont pas nécessairement représentatives.

En cas d'alerte, vérifier les données, les variables affectées et les performances sur des observations nouvellement étiquetées avant de décider d'un réentraînement. Aucun réentraînement automatique n'est déclenché par l'alerte.

## 8. Réentraînement, promotion et rollback

Les hyperparamètres sont regroupés en tête de `src/training.py`. Avec MLflow démarré, pour entraîner une nouvelle version candidate sur les données préparées (sans changer le champion) :

```shell
python -m src.training
```

Pour rafraîchir les données et réexécuter le pipeline sans promotion :

```shell
python -m src.pipeline --refresh
```

La source étant statique, le rafraîchissement peut ne rien changer. Sauvegarder les rapports existants avant toute nouvelle campagne. Comparer les métriques de Validation dans MLflow, vérifier la qualité et la version des données, puis choisir explicitement la version `READY` à promouvoir.

### Tester le rollback des deux versions historiques

Après installation avec l'option A, le champion est V2 et les deux versions sont présentes dans MLflow. Revenir à V1, contrôler son service, puis restaurer V2 :

```shell
python -m src.registry 1
docker compose restart api
docker compose up -d --wait api
python -c "import requests; print(requests.get('http://localhost:8000/health', timeout=10).json())"
python -m src.replay --limit 100

python -m src.registry 2
docker compose restart api
docker compose up -d --wait api
python -c "import requests; print(requests.get('http://localhost:8000/health', timeout=10).json())"
python -m src.replay --limit 100
```

Résultat attendu : FastAPI sert successivement les versions 1 puis 2. Le F1 de replay historique est respectivement de 83,58 % puis 84,85 %. Le même lot est sélectionné à chaque replay avec la graine 42. Dans MLflow, l'alias `champion` et dans l'interface HTML la version de prédiction doivent correspondre à la version active. Le registre neuf créé avec l'option B ne contient initialement qu'une version : entraîner une nouvelle version candidate avant de tester un rollback, et adapter les numéros aux versions présentes dans le registre.

Le rollback local vers V1 a reproduit les cinq métriques du premier replay. La V2 a ensuite été restaurée et vérifiée par FastAPI et Prometheus. Le changement de modèle nécessite un redémarrage de l'API; il n'est pas sans interruption.

## 9. Versionnage et reproductibilité

- Git : code, configurations, documentation et métadonnées DVC.
- DVC : suivi du CSV brut (`data/raw/data.csv.dvc`). Le cache est local; aucun remote DVC n'a été configuré.
- MLflow : paramètres, métriques, artefacts et versions des modèles. Le manifeste SHA-256 relie les expériences aux données. Les expériences initiales précèdent le premier commit Git; la traçabilité du commit ne peut pas être reconstituée rétroactivement.

```shell
python -c "from pathlib import Path; import hashlib; print(hashlib.sha256(Path('data/raw/data.csv').read_bytes()).hexdigest())"
dvc add data/raw/data.csv
dvc status
```

Après extraction des données, la commande `dvc add` permet de reconstruire le cache DVC local d'un clone vierge ; `dvc status` doit alors indiquer que les données sont à jour. Comparer le SHA-256 au hash indiqué à la section 2. Les métadonnées DVC sont déjà versionnées dans le dépôt et aucun push n'est nécessaire pour vérifier le projet. Un ancien état n'est restaurable par `dvc checkout` que si son contenu existe dans le cache ou dans un remote accessible.

Notebook d'exploration : `notebooks/01_exploration.ipynb`. Sélectionner le noyau Python 3.12 de l'environnement `.venv`.

## 10. Tests automatisés et CI/CD

Avec `.venv` activé, depuis la racine du projet :

```shell
python -m ruff check src tests
python -m pytest --cov=src --cov-report=term --cov-report=html --cov-fail-under=50
python -c "import webbrowser; from pathlib import Path; webbrowser.open(Path('htmlcov/index.html').resolve().as_uri())"
```

Le seuil de couverture configuré dans la CI est de 50 %. Les avertissements de dépendances n'empêchent pas la réussite des tests. Les modules d'orchestration sont également vérifiés par les tests d'intégration dans GitHub Actions.

**Dernière validation complète des deux modes.** [Consulter l'exécution CI/CD du commit `372972f`](https://github.com/NongChris39/student-dropout-mlops/actions/runs/50210353617).

| Indicateur | Résultat observé |
|---|---:|
| Ruff | Réussi |
| Tests Pytest | 30/30 |
| Couverture des lignes | 443/612 (72,39 %) |
| Seuil CI | 50 % |
| Reproductibilité V2 (entraînement neuf) | Validée |
| Import des deux modèles historiques | Réussi |
| Service de V2, rollback V1 et restauration V2 | Réussis |
| Simulation de dérive | 2/36 variables (5,56 %) |

Le workflow `.github/workflows/ci-cd.yml` est déclenché sur push vers `main` et pull request ciblant `main` :

- `test-and-smoke` : installation, lint, tests et couverture, construction Docker, pipeline ML complet, comparaison avec V2, démarrage des services, healthcheck, replay et simulation de dérive.
- `pretrained-smoke` : import des modèles historiques dans un registre neuf, vérification de V2, rollback vers V1 et retour à V2, avec replay de 100 observations pour chaque modèle.

Les preuves sont téléchargeables dans les artefacts `test-reports`, `service-logs` et `pretrained-reports` de cette exécution. Les résultats Test de la campagne V2 sont reproduits avec les mêmes données et les mêmes hyperparamètres. Les numéros de version dépendent du registre.

Les runners GitHub hébergés servent d'environnement de test éphémère ; les conteneurs et volumes de test sont nettoyés en fin d'exécution. Le déploiement local est reproductible avec Docker Compose ; aucun runner auto-hébergé et aucun service de production permanent dans GitHub Actions ne sont nécessaires. Les promotions ultérieures en local restent explicites.

## 11. Arrêt et conservation des résultats

Arrêter l'interface utilisateur avec Ctrl+C dans le terminal du lanceur, puis arrêter les conteneurs à la racine du projet :

```shell
docker compose down
```

Ne pas utiliser `docker compose down -v` sur une installation à préserver. Le registre MLflow est conservé dans `mlflow/` ; les volumes Grafana et Prometheus conservent leurs données. Pour reprendre le projet, suivre la section 4.5 sans réentraîner ni réimporter les modèles.

Les résultats expérimentaux historiques, matrices de confusion et rapports sont disponibles dans `reports/model_v1/`, `reports/model_v2/`, `reports/rollback/` et les dossiers de dérive historiques. Les fichiers courants sont régénérés par les commandes décrites ci-dessus. Les données, prédictions individuelles, secrets et base MLflow locale ne doivent pas être publiés.

Aucun commit ni push n'est nécessaire pour installer, lancer et tester la solution après clonage.
