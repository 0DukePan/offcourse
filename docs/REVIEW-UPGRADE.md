# Réponse à la revue — renforcement scientifique et temps réel

Ce document répond point par point à la revue du projet (note 8/10, « très bon PFE ») et indique
pour chaque faiblesse ce qui a été corrigé, ajouté ou volontairement laissé comme limite documentée.
Les artefacts bruts sont dans ce même dossier (`results.json`, `validation.json`, `federated.json`,
`report.html`, `live-dashboard.png`).

## 1. Faiblesses de la revue → corrections et preuves

| Point de la revue | Statut | Ce qui a été fait | Preuve |
|---|---|---|---|
| `StandardScaler` entraîné sur toutes les données d'entraînement, anomalies incluses | **Corrigé** | Le scaler des modèles non supervisés est désormais ajusté **uniquement sur les fenêtres normales d'entraînement** ; la normalisation des séquences LSTM suit la même règle. Un test de régression compare moyenne/écart-type au sous-ensemble normal et vérifie qu'ils diffèrent du split mixte. Tous les résultats et le rapport ont été régénérés. | `src/offcourse/models.py`, `tests/test_models.py::test_unsupervised_scaler_uses_normal_training_windows_only`, `docs/results.json` |
| Validation sur un seul seed | **Ajouté** | Validation sur **5 graines indépendantes** (`20261220, 7, 42, 1234, 2026`), régénération des 110 missions et réentraînement complet à chaque graine ; moyenne ± écart-type. | F1 macro supervisé **0.935 ± 0.014**, F1 anomalie **0.927 ± 0.013**, ROC-AUC **0.997 ± 0.001** ; `docs/validation.json` |
| Pas de validation sur des types de trajectoires inconnus | **Ajouté** | *Leave-one-mission-family-out* : entraînement sur les quatre autres familles, test sur toutes les missions de la famille laissée de côté ; puis seconde source indépendante avec des formes inédites (`figure8`, `spiral`, `cascade`). | F1 macro famille inconnue **0.918 ± 0.028**, F1 anomalie **0.897 ± 0.052** ; `docs/VALIDATION.md` §3–4 |
| Le dataset est entièrement synthétique ; 98 % d'accuracy ne prouvent rien sur un vrai drone | **Limite toujours réelle, mais documentée et testée par domaine** | Deuxième source de télémétrie **indépendante** (`alt_pure_pursuit_v1`) : contrôleur de poursuite pure avec inerties, formes inédites, vent/bruit/capteurs/moteurs différents, planificateur et six anomalies codés séparément. Entraînement sur le simulateur principal → test sur 36 missions / 2 011 fenêtres. Le décalage de domaine est mesuré et affiché : `wind_gust` chute à F1 0.41. Aucun claim sur des vols réels. | Cross-source : exactitude 0.977, F1 macro **0.829**, F1 anomalie **0.847**, ROC-AUC **0.989**, FPR 0.009 ; LSTM AE ROC-AUC **0.960** ; `docs/VALIDATION.md` §4 |
| Pas de PX4 SITL ni de simulation physique avancée ; PX4 + Gazebo souhaité | **Non réalisé dans cet environnement ; limite explicite + point d'insertion** | PX4, Gazebo, AirSim et Unreal Engine ne sont pas installés sur la machine de développement ; aucune image Docker/WSL exploitable n'a été trouvée. Rien n'a été simulé ou prétendu à leur place. La seconde source ajoute une dynamique différente (poursuite pure, inerties de virage et de vitesse) mais reste une simplification cinématique. Le schéma 28 colonnes et `StreamingDetector` sont le seam d'adaptation ULog/MAVLink ; la méthode de branchement est documentée. | `docs/METHODOLOGY.md` §9–10, `docs/DESIGN.md#extension-points`, `src/offcourse/alt_source.py` |
| Détection hors ligne uniquement | **Corrigé** | `StreamingDetector` causal : tampon des 24 derniers ticks, score toutes les 6 nouvelles mesures, mêmes 57 features et même tenseur séquentiel qu'en hors ligne, suivi des spans. Un test rejoue une mission tick par tick et vérifie l'égalité événement par événement avec `score_recording`. | `src/offcourse/streaming.py`, `tests/test_streaming.py`, `docs/METHODOLOGY.md` §6 |
| Dashboard 3D en temps réel (visualiser drone, trajectoire prévue, trajectoire réelle, anomalies en direct) | **Ajouté** | `offcourse live` rejoue une mission à 5 Hz (ou `--speed N`), sert un serveur HTTP local et une page HTML **autonome** (Canvas 3D, aucun asset externe) : route prévue, trajectoire rapportée, trajectoire réelle simulée, spans d'anomalie en rouge, drone + cap, télémétrie, probabilité, chronologie, fenêtre de vérité étiquetée « simulation only ». Interaction souris (orbite/zoom). Capture committée dans `docs/live-dashboard.png`. | `src/offcourse/live.py`, `dashboard_page.py`, `tests/test_live.py`, README section « Live 3D dashboard » |
| LSTM Autoencoder ou Transformer pour les dépendances temporelles, comparé aux trois modèles | **Ajouté (LSTM)** | Autoencodeur LSTM encodeur–décodeur en **NumPy pur** (aucune dépendance PyTorch/TensorFlow) : 20 canaux par tick regroupés en 12 pas de temps, latent 16, 30 époques Adam, entraîné uniquement sur les séquences normales, seuil au 99ᵉ centile. Rétropropagation temporelle analytique vérifiée par différences finies dans les tests. Quatrième modèle dans le benchmark et le rapport HTML. | Benchmark : ROC-AUC **0.966**, F1 0.561, FPR 0.016 ; multi-seed ROC-AUC **0.973 ± 0.004** ; cross-source ROC-AUC **0.960** (meilleur non supervisé) ; `src/offcourse/lstm.py`, `sequences.py`, `tests/test_temporal.py` |
| Federated Learning — extension ambitieuse | **Ajouté (expérience simulée)** | FedAvg sur 5 clients non-IID (une famille de mission par drone), autoencodeur MLP NumPy 57→16→57. Seuls les poids, les statistiques agrégées de normalisation et un quantile scalaire de seuil sont échangés ; aucune fenêtre brute ne quitte un client. Comparaison avec un modèle centralisé de même architecture et même budget. | AUC FedAvg **0.968**, F1 **0.571**, FPR 0.012 contre AUC 0.968, F1 0.559, FPR 0.013 pour le centralisé ; `src/offcourse/federated.py`, CLI `offcourse federated`, `docs/federated.json`, `tests/test_federated.py` |
| Séparation train/test par mission | **Conservée** | Le split reste par mission (70/30 stratifié), jamais par fenêtre ; les validations famille inconnue et cross-source gardent des missions entièrement disjointes. | `src/offcourse/dataset.py`, `tests/test_dataset.py` |

## 2. Ce qui n'a pas pu être fait ici (et pourquoi)

- **PX4 SITL + Gazebo / AirSim / Unreal Engine** : absents de la machine (`px4`, `gazebo`, `gz`
  introuvables ; WSL arrêté ; pas de GPU). Installer une pile complète aurait été lourd et risqué
  pour la machine. Le projet fournit à la place une **deuxième source indépendante** et documente
  précisément l'adaptateur à écrire pour un journal ULog/MAVLink ou un export PX4.
- **Données de vol réelles** : aucun journal réel n'est embarqué ni prétendu. La limite « les
  métriques ne sont pas une validation sur un vrai drone » reste explicitement écrite dans le
  README, `docs/METHODOLOGY.md` et `docs/PROJET.md`.
- **Déploiement embarqué** : la détection causale tourne sur ordinateur face à un flux simulé, sans
  garantie temps dur ni firmware de contrôleur de vol.
- **Transformer** : le LSTM a été choisi pour rester installable sans runtime profond ; un
  Transformer reste une comparaison possible.

## 3. Pour viser 18–19/20 : ce qui manque encore

1. **PX4 SITL + Gazebo** : générer des missions, exporter la télémétrie au schéma 28 colonnes (ou
   brancher `StreamingDetector` sur MAVLink/ULog), réentraîner/évaluer et comparer aux résultats
   synthétiques ci-dessus.
2. **Logs réels ou AirSim** : deuxième validation indépendante réelle avec les mêmes métriques
   (le ventilateur de domaine `wind_gust` montre déjà pourquoi c'est nécessaire).
3. **Détection embarquée** : portage C++/Rust ou export ONNX du détecteur, mesure de latence et de
   consommation sur cible edge.
4. **Anomalies inconnues (open-set)** et défauts multiples : le benchmark actuel est fermé à six
   classes et une anomalie par mission.
5. **Modèle 6-DOF** : remplacer la dynamique cinématique par une Dynamique de corps rigide
   (moments, poussée, aérodynamique) pour améliorer le réalisme physique.

## 4. Chiffres clés après corrections

| Vérification | Résultat principal |
|---|---|
| Benchmark par défaut (seed 20261220) | supervisé exactitude **0.980**, F1 macro **0.919**, F1 anomalie **0.922**, ROC-AUC **0.995**, FPR **0.005** ; LSTM AE ROC-AUC 0.966 ; MLP AE 0.958 ; IF 0.907 |
| Multi-seed (5 × 110 missions) | F1 macro **0.935 ± 0.014**, F1 anomalie **0.927 ± 0.013**, ROC-AUC **0.997 ± 0.001** ; LSTM AE ROC-AUC 0.973 ± 0.004 |
| Famille de mission inconnue | F1 macro **0.918 ± 0.028**, F1 anomalie **0.897 ± 0.052** |
| Seconde source indépendante | exactitude 0.977, F1 macro **0.829**, F1 anomalie **0.847**, ROC-AUC **0.989** ; LSTM AE ROC-AUC **0.960** ; `wind_gust` F1 0.41 |
| Fédéré FedAvg (5 clients non-IID) | ROC-AUC **0.968**, F1 **0.571**, FPR 0.012 (centralisé : 0.968 / 0.559 / 0.013) |
| Temps réel | parité causale événement par événement avec le hors-ligne ; dashboard 3D servant `/` et `/api/state` |

## 5. Reproduction

```sh
pip install -e ".[dev]"
pytest -q
offcourse demo --out offcourse-demo --open
offcourse live --model offcourse-demo/model.joblib --open
offcourse validate --out validation.json
offcourse federated --data offcourse-demo/dataset --out federated.json
python scripts/generate_validation.py
python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib
```

## 6. Conclusion honnête

La faiblesse la plus grave de la revue (fuite du scaler dans la comparaison non supervisée) est
corrigée et couverte par un test. Les angles morts de validation (un seul seed, une seule géométrie
de test, aucune source indépendante) sont comblés par des expériences reproductibles avec des
chiffres moyens/écarts-types. La détection hors ligne est complétée par un flux causal temps réel et
un dashboard 3D. Le LSTM autoencoder et le FedAvg sont ajoutés et comparés. En revanche, **PX4
SITL/Gazebo et des données de vol réelles ne sont toujours pas intégrés** : ce serait le prochain
saut qualitatif pour un niveau recherche, et le projet le dit clairement au lieu de le surestimer.
