# État des vérifications avant remise

Dernière mise à jour : 16 décembre 2026.

## Validations locales réalisées

- [x] Environnement Python 3.12, environnement virtuel et dépendances installées.
- [x] Extraction du CSV officiel UCI 697 : 4 424 observations, 36 variables explicatives, aucune valeur manquante ni doublon dans les données brutes.
- [x] Analyse exploratoire, séparation stratifiée 60/20/20 et prétraitement ajusté sur Train.
- [x] Entraînement de deux familles (régression logistique et Random Forest), suivi MLflow et registre de modèles.
- [x] Versionnage local DVC et vérification du hash des données. Commit et publication encore à effectuer.
- [x] Tests automatisés, y compris Evidently : 15/15 réussis, couverture de 359/445 instructions (80,67 %), Ruff sans violation lors de la validation de l'étape 12.
- [x] Construction Docker, démarrage des quatre services, API fonctionnelle et modèle champion V2 conservé après reconstruction.
- [x] Monitoring Prometheus/Grafana, journaux structurés et rejeu de données étiquetées.
- [x] Data Drift : 0/36 variables sur Test original, 2/36 sur Test modifié, 19/36 sur les 228 requêtes de démonstration.
- [x] Rapports Evidently et alertes WARNING lors de l'exécution du module avec dérive détectée.
- [x] Test de robustesse sur la V1 après perturbation artificielle des notes ; classes historiques conservées.
- [x] Réentraînement, enregistrement V2, promotion, rollback V1 et restauration V2. Les cinq métriques du lot de 100 observations sont identiques avant et après rollback V1.
- [x] Traçabilité Git : transmission de GIT_COMMIT vérifiée localement ; reconstruction Docker réussie après modification.

## Contrôles restant à effectuer

- [ ] Confirmer auprès de l'enseignant la validation du sujet et l'exception éventuelle au seuil de 5 000 observations (4 424 disponibles).
- [ ] Relancer les tests complets après la dernière modification de git_revision() ; relever la couverture finale.
- [ ] Vérifier le README actualisé, les fichiers à publier, les métadonnées DVC et l'absence de secrets ou de journaux de prédictions dans Git.
- [ ] Créer le premier commit, publier sur GitHub et vérifier l'exécution réelle de GitHub Actions (CI et déploiement de test).
- [ ] Configurer et valider le déploiement persistant sur un runner dédié de confiance si nécessaire pour satisfaire le cahier des charges.
- [ ] Actualiser le rapport technique, le dossier de conception si nécessaire et la présentation avec les résultats et captures réels ; produire le PDF et enregistrer la vidéo de démonstration.

## Limites à documenter

- Prototype pédagogique ; ne pas utiliser pour des décisions réelles concernant des étudiants.
- La classe Enrolled est regroupée avec Graduate, sans constituer une réussite finale confirmée. Les variables des deux semestres ne sont pas disponibles à l'inscription ; l'absence de dates individuelles de décrochage limite l'interprétation prospective.
- Les tests de performance V1 et V2 réutilisent le même ensemble Test. Le rejeu de 100 observations n'est pas une population de production indépendante.
- Les requêtes de démonstration ne sont pas représentatives d'une population réelle. La dérive simulée ne démontre pas une dégradation réelle en production. Les alertes sont produites lors de l'exécution du module, sans planification périodique.
- Les modules pipeline.py et replay.py n'étaient pas couverts par les tests automatisés lors du dernier bilan, malgré des validations manuelles du rejeu et des étapes du pipeline. L'exécution complète en CI reste à confirmer.
- Le cache DVC est local ; les données officielles peuvent être téléchargées à nouveau et vérifiées par hash. Aucun stockage DVC distant n'a été validé.
- Les anciennes expériences MLflow V1/V2 ne sont pas rétroactivement associées à un commit Git.

Ne pas présenter le CI/CD comme validé avant son exécution effective.
