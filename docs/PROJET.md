# Simulation et détection des anomalies comportementales dans les trajectoires des UAV par apprentissage automatique

**Proposé par :** Bahia ZEBBANE, Sana MEDJADBA  
**Implémentation :** dépôt `offcourse` — simulateur de vol, injection d'anomalies, extraction de
caractéristiques, détection par apprentissage automatique, validation scientifique, détection en
temps réel avec tableau de bord 3D et apprentissage fédéré simulé.

---

## 1. Contexte

Les véhicules aériens sans pilote (UAV) sont de plus en plus utilisés pour la surveillance, la
cartographie, l'inspection et la livraison. Leur fonctionnement repose sur un ensemble de capteurs
(GPS, baromètre, centrale inertielle, compas, moteurs, batterie), un système de contrôle de vol et
un autopilote qui suit des missions et des trajectoires prédéfinies.

Une déviation comportementale — brouillage ou usurpation GPS, rafale de vent, panne moteur, défaut
de compas, saut de waypoint — laisse des traces dans la télémétrie, mais ces traces sont noyées
dans le bruit des capteurs et la variabilité normale du vol. L'objectif est de reproduire ce
comportement en simulation, de constituer une base de données de vols normaux et anormaux, puis
d'entraîner et comparer des détecteurs par apprentissage automatique.

## 2. Objectifs

1. Construire un environnement de simulation **déterministe** reproduisant le vol d'un UAV et
   générant une télémétrie réaliste sur 28 colonnes.
2. Générer plusieurs familles de missions et de trajectoires (normales et déviantes) avec des
   étiquettes temporelles fiables.
3. Extraire des caractéristiques interprétables par fenêtres glissantes (57 caractéristiques
   tabulaires) et une représentation séquentielle par tick (20 canaux, 12 pas de temps) à partir
   des seules données embarquées, sans utiliser la vérité terrain cachée.
4. Entraîner et évaluer des modèles d'apprentissage automatique :
   - non supervisés, entraînés **uniquement** sur des vols normaux : Isolation Forest, autoencodeur
     MLP et autoencodeur LSTM temporel ;
   - supervisé, pour détecter et attribuer la classe d'anomalie : HistGradientBoosting.
5. Renforcer la validation scientifique au-delà d'un seul découpage favorable : plusieurs graines,
   validation sur une famille de trajectoire inconnue (*leave-one-family-out*), et validation
   croisée sur une **deuxième source de télémétrie indépendante**.
6. Passer de la détection hors ligne à une **détection causale en temps réel** et à un tableau de
   bord 3D temps réel.
7. Explorer l'**apprentissage fédéré** (FedAvg) sur des clients non-IID sans partage de données
   brutes.
8. Produire un rapport HTML autonome et reproductible contenant les métriques, la matrice de
   confusion, l'importance des variables et des exemples de trajectoires.

## 3. Démarche réalisée

### 3.1 Simulateur principal (`src/offcourse/simulator.py`)

Le simulateur principal est volontairement **cinématique et comportemental** plutôt qu'un modèle
6-DOF : l'objectif est d'obtenir des signatures de télémétrie réalistes et un banc d'essai rapide,
déterministe et exécutable sans GPU ni Unreal Engine.

- Autopilote à suivi de waypoints avec limitation de vitesse de virage, d'accélération horizontale
  et de vitesse verticale.
- L'autopilote utilise la **position GPS rapportée** et le **cap compas rapporté** : une anomalie
  de capteur modifie donc réellement la trajectoire volée, elle n'est pas qu'une colonne décorative.
- Vent de base variable, bruit de capteurs (GPS, baromètre, compas, attitude, gyroscope, IMU,
  moteurs, batterie), modèle de consommation batterie.
- Cinq familles de missions : `survey` (balayage en serpentin), `corridor` (inspection linéaire),
  `perimeter` (patrouille polygonale), `delivery` (aller-retour), `orbit` (transit + orbite).
- Fréquence de télémétrie : 5 Hz (pas de temps 0,2 s), 28 colonnes au schéma documenté dans
  `docs/DESIGN.md`.

### 3.2 Anomalies injectées (`src/offcourse/anomalies.py`)

| Classe | Mécanisme simulé | Signature principale |
|---|---|---|
| `gps_spoofing` | dérive lisse de la position/altitude GPS par rapport à la vérité IMU | résidu GPS–IMU, résidu GPS–baromètre, déviation de trajectoire |
| `gps_jamming` | perte de satellites, HDOP élevé, gigue de position/vitesse | nombre de satellites, HDOP, gigue de position, résidu GPS–IMU |
| `wind_gust` | rafale latérale/verticale ajoutée au vent | angle de dérive vent (cap–route), écart vitesse sol/aéroportée, accélération |
| `motor_fault` | perte de poussée d'un moteur, couple de lacet et perte d'altitude | déséquilibre des moteurs, saturation, vitesse verticale, batterie |
| `compass_fault` | biais de cap progressif sur le compas | résidu compas–gyroscope, écart cap–route, trajectoire incurvée |
| `waypoint_skip` | saut de deux items de mission dans la guidance | saut d'indice de waypoint, saut de distance au waypoint, virage brutal |

Chaque anomalie est injectée dans une fenêtre temporelle connue d'une mission ; la mission est
simulée une première fois sans anomalie pour choisir une fenêtre au milieu du vol.

### 3.3 Caractéristiques (`features.py`, `sequences.py`)

Fenêtres de 24 ticks (4,8 s) avec pas de 6 ticks (1,2 s). Les **57 caractéristiques tabulaires**
sont calculées uniquement à partir des colonnes de télémétrie observées :

- cinématique : vitesse sol, vitesse verticale, accélérations IMU, à-coups, assiette ;
- suivi de route : distance au waypoint actif, erreur de cap/route vers le waypoint, saut d'indice
  et de distance, vitesse de progression ;
- cohérence capteurs : résidu compas–gyroscope, résidu GPS–IMU (dérivée de vitesse GPS vs
  accéléromètre), résidu GPS–baromètre, qualité GPS (satellites, HDOP) ;
- actionneurs et énergie : dispersion/minimum des moteurs, saturation, chute de batterie ;
- aérodynamique : écart vitesse sol–vitesse aéroportée, angle de dérive.

Pour le modèle temporel, **20 canaux par tick** sont calculés (vitesse, vitesse verticale, taux de
lacet compas/gyroscope et leur résidu, écart cap–route, accélérations et jerk, résidus GPS–IMU et
GPS–baromètre, satellites/HDOP, moteurs, distance et saut de waypoint, erreur de routage, altitude,
roulis). Chaque fenêtre de 24 ticks est regroupée en **12 pas de temps**, ce qui donne un tenseur
`(fenêtres, 12, 20)` ; la normalisation est ajustée uniquement sur les séquences normales
d'entraînement.

### 3.4 Modèles, temps réel et validation (`models.py`, `lstm.py`, `streaming.py`, `validation.py`, `federated.py`)

- **Split par mission** : 70/30 stratifié par famille de mission et par classe, afin qu'aucune
  fenêtre d'une mission d'entraînement ne fuite vers le test.
- **Standardisation sans fuite** : le `StandardScaler` des modèles non supervisés est ajusté
  **uniquement sur les fenêtres normales d'entraînement** (les anomalies n'influencent ni la moyenne
  ni l'écart-type). Le classifieur supervisé travaille sur les caractéristiques brutes.
- **Isolation Forest**, **autoencodeur MLP** et **autoencodeur LSTM** entraînés uniquement sur les
  fenêtres/séquences normales d'entraînement ; seuil = 99ᵉ centile des scores normaux
  d'entraînement.
  - L'autoencodeur LSTM est implémenté en NumPy pur (encodeur LSTM → latent 16 → décodeur LSTM →
    sortie linéaire, rétropropagation temporelle analytique vérifiée par différences finies), sans
    dépendance à PyTorch/TensorFlow.
- **HistGradientBoostingClassifier** entraîné sur toutes les fenêtres étiquetées, avec pondération
  des classes ; il prédit la classe (normale ou type d'anomalie).
- **Validation multi-graines** : 5 graines indépendantes (`20261220, 7, 42, 1234, 2026`), chaque
  fois 110 missions régénérées et modèles réentraînés ; moyenne et écart-type des métriques.
- **Famille de trajectoire inconnue** : validation croisée *leave-one-family-out* — entraînement sur
  les quatre autres familles (split d'entraînement), test sur toutes les missions de la famille
  laissée de côté (821–823 fenêtres selon la famille).
- **Deuxième source de télémétrie indépendante** (`alt_pure_pursuit_v1`, `alt_source.py`) :
  géométries inédites (`figure8`, `spiral`, `cascade`), contrôleur de poursuite pure avec inerties
  de vitesse de virage et de vitesse, vent/bruit/modèle moteur différents et implémentation
  indépendante des six anomalies. Le modèle est entraîné sur le simulateur principal et testé sur
  36 missions (12 normales + 24 anomalies, 2 011 fenêtres) de cette seconde source.
- **Détection en temps réel** (`StreamingDetector`) : tampon causal des 24 derniers ticks, score
  toutes les 6 nouvelles mesures, mêmes caractéristiques et séquence que hors ligne (égalité
  vérifiée par test avec `score_recording`), suivi des spans d'anomalie.
- **Tableau de bord 3D temps réel** (`offcourse live`) : serveur HTTP local, page HTML autonome
  (Canvas, sans aucune ressource externe) affichant trajectoire prévue, trajectoire rapportée,
  trajectoire réelle simulée, spans détectés, télémétrie, probabilité d'anomalie et chronologie.
- **Apprentissage fédéré simulé** (`offcourse federated`) : 5 clients non-IID (une famille de
  mission par client), autoencodeur MLP NumPy, FedAvg pondéré sur 6 tours × 2 époques locales. Seuls
  les poids, les statistiques agrégées de normalisation et un quantile scalaire de seuil sont
  échangés ; aucune fenêtre brute ne quitte un client. Comparaison avec un modèle centralisé de
  même architecture et même budget d'époques.
- Métriques : précision, rappel, F1, ROC-AUC, aire sous la courbe précision-rappel, taux de faux
  positifs, précision/rappel/F1 par classe, matrice de confusion, importance par permutation.

## 4. Résultats (graine `20261220`)

### 4.1 Benchmark par défaut

Base par défaut : **110 missions** (50 normales + 60 anomalies, 10 par classe), 21 062 ticks,
4 190 s de vol simulé, 2 283 fenêtres d'entraînement et 853 fenêtres de test (dont 106 anomalies).

| Détecteur | Précision | Rappel | F1 | ROC-AUC | Taux de faux positifs |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervisé) | 0,959 | 0,887 | **0,922** | 0,995 | 0,005 |
| Autoencodeur MLP (normal seul) | 0,887 | 0,443 | 0,591 | 0,958 | 0,008 |
| Autoencodeur LSTM (normal seul) | 0,793 | 0,434 | 0,561 | 0,966 | 0,016 |
| Isolation Forest (normal seul) | 0,722 | 0,245 | 0,366 | 0,907 | 0,013 |

Le modèle supervisé atteint **98,0 % d'exactitude** et **0,919 de F1 macro** sur les sept classes.
Les meilleures variables sont l'angle de dérive cap–route, le résidu GPS–baromètre, le saut
d'indice de waypoint, le nombre de satellites GPS et la dispersion des moteurs. Les modèles non
supervisés classent bien les anomalies (ROC-AUC 0,907–0,966) mais un seuil global au 99ᵉ centile
reste conservateur ; l'autoencodeur LSTM obtient le meilleur ROC-AUC non supervisé.

Rapport complet : [`docs/report.html`](report.html) ; métriques brutes : [`docs/results.json`](results.json).

### 4.2 Validation scientifique renforcée

Détails complets, tables par famille et par classe : [`docs/VALIDATION.md`](VALIDATION.md) ;
données brutes : [`docs/validation.json`](validation.json) et [`docs/federated.json`](federated.json).

| Vérification | Ce qui est laissé de côté | Résultat principal |
|---|---|---|
| **Multi-graines** (5 graines × 110 missions, réentraînement complet) | nouveau jeu de données et nouveaux modèles à chaque graine | F1 macro supervisé **0,935 ± 0,014**, F1 anomalie **0,927 ± 0,013**, ROC-AUC **0,997 ± 0,001**, taux de faux positifs **0,009 ± 0,002** ; ROC-AUC non supervisé : MLP 0,975 ± 0,009, LSTM 0,973 ± 0,004, Isolation Forest 0,925 ± 0,014 |
| **Famille de trajectoire inconnue** (*leave-one-family-out*, moyenne des 5) | toute la géométrie d'une famille de mission ; entraînement sur les quatre autres familles | F1 macro **0,918 ± 0,028**, F1 anomalie **0,897 ± 0,052** ; de 0,876 (`survey`) à 0,960 (`corridor`) |
| **Seconde source indépendante** (entraînement principal → test `alt_pure_pursuit_v1`) | trois formes inédites, contrôleur, bruit, capteurs et anomalies codés séparément ; 36 missions / 2 011 fenêtres | exactitude 0,977, F1 macro **0,829**, F1 anomalie **0,847**, rappel 0,821, ROC-AUC **0,989**, faux positifs 0,009 ; autoencodeur LSTM ROC-AUC **0,960** (meilleur non supervisé). `wind_gust` chute à **0,41** de F1 : le décalage de domaine est visible et documenté |
| **Apprentissage fédéré FedAvg** (5 clients non-IID, 6 tours × 2 époques locales) | aucune fenêtre brute partagée ; évaluation sur le split de test | ROC-AUC **0,968**, F1 **0,571**, faux positifs 0,012 contre ROC-AUC 0,968, F1 0,559, faux positifs 0,013 pour le modèle centralisé |

### 4.3 Tableau de bord 3D temps réel

![Tableau de bord temps réel offcourse](live-dashboard.png)

```sh
offcourse live --model offcourse-demo/model.joblib --open
```

Capture obtenue en rejouant une mission `orbit` avec `gps_spoofing` : la trajectoire prévue (tirets
clairs), la trajectoire rapportée (bleu, rouge pendant l'anomalie détectée), la trajectoire réelle
simulée (pointillés verts), le drone, les spans détectés et la chronologie de probabilité sont
affichés en direct dans une page autonome sans aucune dépendance externe.

### 4.4 Plateforme web 3D interactive (v0.3.0)

![Plateforme web 3D interactive offcourse](web-app.png)

`offcourse serve` ajoute une plateforme locale de contrôle de mission et de supervision d'anomalies
(FastAPI + WebSocket + SPA React/TypeScript/Three.js/ECharts), sans remplacer le simulateur, le
schéma de télémétrie, les modèles, le tableau de bord `live` ni la CLI existants. Elle réutilise le
même `StreamingDetector` causal, les mêmes bundles `offcourse-model-v2` et les mêmes features
(57 features, fenêtre 24 ticks / stride 6, tenseur séquence 12×20) :

- **Jumeau numérique** : quadricoptère GLB local projeté (PBR, licence MIT et empreinte SHA-256
  documentées dans `docs/GLB_LICENSE.md`), environnement PMREM procédural, tone mapping ACES,
  ombres dynamiques, terrain et bâtiments/arbres instanciés.
- **Trois trajectoires distinctes** : route planifiée (cyan pointillé), vérité physique du
  simulateur (vert, simulation/indépendant uniquement), GPS mesuré (violet pointillé, seule entrée
  de l'inférence et de la navigation), plus les segments rouges des anomalies détectées et un
  segment d'écart mesuré→plan. Les replays d'enregistrements suivent le GPS mesuré et indiquent
  explicitement l'absence de vérité physique.
- **Inférence causale en ligne** : une ligne de télémétrie à la fois, sans vérité terrain ni lignes
  futures ; comparaison par branche (HGB supervisé, Isolation Forest, autoencodeurs MLP/LSTM),
  explications par rapport aux statistiques normales d'entraînement, métriques événementielles
  (précision/rappel/F1/latence/faux positifs/manqués) lorsque la vérité existe.
- **Replay et seek déterministes** : timeline interactive, seek par tick ou par temps
  (`dernière ligne avec t_s <= cible`), reconstruction du préfixe causal à l'identique, ralenti
  0,25×/0,5×, jusqu'à 8×, pause/reprise/redémarrage, WebSocket avec `seq`/`generation` et reconnexion
  sans doublon.
- **Indices 3D par anomalie** : vecteur d'écart GPS/vérité, nuage de gigue GNSS et anneau HDOP,
  vecteurs vent/vitesse sol/air, barres de sortie moteur normalisée, anneau de cap boussole,
  waypoints sautés fantômes — tous dérivés de la télémétrie et du modèle réels.
- **Sémantique honnête** : moteurs = sortie normalisée 0–1 (jamais RPM) ; `confidence` (probabilité
  de classe maximale non calibrée), score d'anomalie `1 − P(normal)` non calibré, scores non
  supervisés et ratio score/seuil distincts ; sévérité opérationnelle = heuristique d'affichage
  explicitement étiquetée. Les modes de source sont affichés en permanence
  (`precomputed_simulation_playback`, `precomputed_independent_playback`, `recording_replay`) ;
  `live_telemetry` est réservé et l'entrée « adapter not connected » est désactivée — aucun flux
  matériel/PX4 n'est connecté (voir `docs/PX4_INTEGRATION.md`).
- **Caméras, PiP et qualité adaptative** : Orbit/Follow/FPV/Top avec transitions, caméra secondaire
  en incrustation, plein écran, paliers Auto/High/Balanced/Performance selon les FPS mesurés.
- **Rapports et validation** : export JSON/HTML autonome depuis l'état réel de la session, artefacts
  de validation et d'importance des variables, états « indisponible » explicites.

Détails techniques et contrat REST/WebSocket : `docs/WEB_PLATFORM.md`.

## 5. Limites et perspectives

- **Données synthétiques uniquement.** Les résultats mesurent la chaîne de traitement sur deux
  simulateurs indépendants ; ils ne constituent toujours pas une validation sur des vols réels.
- **PX4 SITL / Gazebo / AirSim / Unreal Engine non intégrés.** Ces outils n'étaient pas disponibles
  dans l'environnement de développement ; la seconde source `alt_pure_pursuit_v1` est un
  simulateur indépendant (poursuite pure, dynamique simplifiée), pas PX4/Gazebo. Le schéma de
  télémétrie à 28 colonnes et `StreamingDetector` constituent le point d'insertion pour un
  adaptateur ULog/MAVLink ou des journaux réels.
- **Modèle physique simplifié.** Le simulateur principal est cinématique (pas de dynamique 6-DOF
  complète, pas d'aérodynamique détaillée) ; la seconde source ajoute des inerties de virage et de
  vitesse mais reste une simplification.
- **Temps réel sur ordinateur, pas embarqué.** La détection causale et les tableaux de bord
  tournent sur un ordinateur portable face à un flux simulé ou rejoué ; aucun déploiement sur
  contrôleur de vol ni garantie de latence temps dur.
- **Plateforme web : lecture précalculée, pas de flux matériel en direct.** Les sessions
  simulation/indépendante sont précalculées puis diffusées tick par tick avec une inférence causale
  en ligne ; les enregistrements sont des replays CSV. Aucun adaptateur PX4/MAVLink ou capteur réel
  n'est connecté (`live_telemetry` réservé). `confidence`, scores d'anomalie et entropie de classe
  sont des sorties de modèle non calibrées ; la sévérité opérationnelle est une heuristique
  d'affichage. Le GLB du quadricoptère est un actif procédural du projet (MIT), pas un modèle
  d'aéronef certifié.
- **Fédération simulée.** Les clients sont des partitions non-IID de fenêtres normales simulées,
  pas des drones physiques déployés.
- **Une anomalie par mission, un véhicule.** Les défauts multiples, les interactions multi-drones et
  les anomalies inconnues (*open-set*) ne sont pas évalués.
- **Perspectives :** intégration PX4 SITL + Gazebo et import ULog, validation sur logs de vol réels,
  détection embarquée, anomalies inconnues, fusion multi-drones, explicabilité par fenêtre.

## 6. Utilisation

```sh
pip install -e .
offcourse demo --open
offcourse live --model offcourse-demo/model.joblib --open
pip install -e ".[web]"
offcourse serve --port 8000          # plateforme 3D interactive (SPA construite dans frontend/dist)
offcourse validate --out validation.json
offcourse federated --data offcourse-demo/dataset --out federated.json
offcourse simulate --out dataset
offcourse train --data dataset --model model.joblib --results results.json --report report.html
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv --json
pytest -q
```

Frontend et Docker :

```sh
cd frontend
npm ci && npm run typecheck && npm test && npm run build
npx playwright install --with-deps chromium && npx playwright test
cd ..
docker build -t offcourse-web:0.3.0 . && docker run --rm -p 8000:8000 offcourse-web:0.3.0
```

Régénération des artefacts committés :

```sh
python scripts/generate_benchmark.py
python scripts/generate_validation.py
python scripts/generate_federated.py
python scripts/capture_live_dashboard.py --model offcourse-demo/model.joblib
python scripts/build_web_artifact.py
# captures docs/web-app*.png : npx playwright test (depuis frontend/)
```
