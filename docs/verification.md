# État des vérifications avant remise

Dernière mise à jour : 16 décembre 2026.

## Validations locales réalisées

- [x] Environnement Python 3.12, environnement virtuel et dépendances installées.
- [x] Extraction du CSV officiel UCI 697 : 4 424 observations, 36 variables explicatives, aucune valeur manquante ni doublon dans les données brutes.
- [x] Analyse exploratoire, séparation stratifiée 60/20/20 et prétraitement ajusté sur Train.
- [x] Entraînement de deux familles (régression logistique et Random Forest), suivi MLflow et registre de modèles.
- [x] Versionnage local DVC et vérification du hash des données. Métadonnées DVC incluses dans le premier commit publié.
- [x] Tests automatisés, y compris Evidently : 15/15 réussis, couverture de 362/449 lignes (80,62 %), Ruff sans violation après la dernière modification de traçabilité Git.
- [x] Construction Docker, démarrage des quatre services, API fonctionnelle et modèle champion V2 conservé après reconstruction.
- [x] Monitoring Prometheus/Grafana, journaux structurés et rejeu de données étiquetées.
- [x] Data Drift : 0/36 variables sur Test original, 2/36 sur Test modifié, 19/36 sur les 228 requêtes de démonstration.
- [x] Rapports Evidently et alertes WARNING lors de l'exécution du module avec dérive détectée.
- [x] Test de robustesse sur la V1 après perturbation artificielle des notes ; classes historiques conservées.
- [x] Réentraînement, enregistrement V2, promotion, rollback V1 et restauration V2. Les cinq métriques du lot de 100 observations sont identiques avant et après rollback V1.
- [x] Traçabilité Git : transmission de GIT_COMMIT vérifiée localement ; reconstruction Docker réussie après modification.

## Validations GitHub réalisées

- [x] Dépôt privé et premier commit `c721518` publiés.
- [x] Première exécution CI/CD sur push vers `main` réussie (6 min 19 s).
- [x] Ruff et 15 tests réussis ; couverture GitHub de 358/449 lignes (79,73 %), supérieure au seuil CI de 50 %.
- [x] Construction Docker, entraînement et déploiement de test automatiques ; API vérifiée et rejeu de 30 observations.
- [x] Random Forest de même configuration que la V2 locale : mêmes métriques Test, même matrice de confusion et même SHA-256 des données.
- [x] Simulation Evidently : 2/36 variables en dérive (5,56 %), au-dessus du seuil de 5 %.
- [x] Artefacts `test-reports` et `service-logs` récupérés et vérifiés.

## Contrôles restant à effectuer

- [ ] Confirmer auprès de l'enseignant la validation du sujet et l'exception éventuelle au seuil de 5 000 observations (4 424 disponibles).
- [ ] Vérifier les dernières modifications de documentation et les fichiers à publier avant la remise finale ; confirmer l'absence de secrets et de journaux de prédictions détaillés dans Git.
- [ ] Publier le workflow simplifié (actions actualisées, suppression de `deploy-local`) et valider une nouvelle exécution sur GitHub. Le déploiement de test est déjà démontré ; la mise à jour locale reste manuelle. Aucun runner auto-hébergé n'est prévu.
- [ ] Actualiser le rapport technique, le dossier de conception si nécessaire et la présentation avec les résultats et captures réels ; produire le PDF et enregistrer la vidéo de démonstration.

## Limites à documenter

- Prototype pédagogique ; ne pas utiliser pour des décisions réelles concernant des étudiants.
- La classe Enrolled est regroupée avec Graduate, sans constituer une réussite finale confirmée. Les variables des deux semestres ne sont pas disponibles à l'inscription ; l'absence de dates individuelles de décrochage limite l'interprétation prospective.
- Les tests de performance V1 et V2 réutilisent le même ensemble Test. Le rejeu de 100 observations n'est pas une population de production indépendante.
- Les requêtes de démonstration ne sont pas représentatives d'une population réelle. La dérive simulée ne démontre pas une dégradation réelle en production. Les alertes sont produites lors de l'exécution du module, sans planification périodique.
- Les modules pipeline.py et replay.py n'étaient pas couverts par les tests automatisés lors du dernier bilan, malgré des validations manuelles du rejeu et des étapes du pipeline. Le pipeline complet et le replay ont été exécutés avec succès dans le premier workflow distant.
- Le cache DVC est local ; les données officielles peuvent être téléchargées à nouveau et vérifiées par hash. Aucun stockage DVC distant n'a été validé.
- Les anciennes expériences MLflow V1/V2 ne sont pas rétroactivement associées à un commit Git.

La première exécution CI/CD est validée. Ne pas présenter la nouvelle configuration comme validée avant sa propre exécution réussie.
