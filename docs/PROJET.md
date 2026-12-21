# Simulation et détection des anomalies comportementales dans les trajectoires des UAV par apprentissage automatique

**Proposé par :** Bahia ZEBANE, Sana MEDJADBA  
**Implémentation :** dépôt `offcourse` — simulateur de vol, injection d'anomalies, extraction de
caractéristiques et détection par apprentissage automatique.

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
   générant une télémétrie réaliste.
2. Générer plusieurs familles de missions et de trajectoires (normales et déviantes) avec des
   étiquettes temporelles fiables.
3. Extraire des caractéristiques interprétables par fenêtres glissantes à partir des seules
   données embarquées (sans utiliser la vérité terrain cachée).
4. Entraîner et évaluer des modèles d'apprentissage automatique :
   - non supervisés, entraînés uniquement sur des vols normaux (Isolation Forest, autoencodeur MLP) ;
   - supervisé, pour détecter et attribuer la classe d'anomalie (HistGradientBoosting).
5. Produire un rapport HTML autonome et reproductible contenant les métriques, la matrice de
   confusion, l'importance des variables et des exemples de trajectoires.

## 3. Démarche réalisée

### 3.1 Simulateur (`src/offcourse/simulator.py`)

Le simulateur est volontairement **cinématique et comportemental** plutôt qu'un modèle 6-DOF :
l'objectif est d'obtenir des signatures de télémétrie réalistes et un banc d'essai rapide,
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

### 3.3 Caractéristiques (`src/offcourse/features.py`)

Fenêtres de 24 ticks (4,8 s) avec pas de 6 ticks (1,2 s). Les **57 caractéristiques** sont
calculées uniquement à partir des colonnes de télémétrie observées :

- cinématique : vitesse sol, vitesse verticale, accélérations IMU, à-coups, assiette ;
- suivi de route : distance au waypoint actif, erreur de cap/route vers le waypoint, saut d'indice
  et de distance, vitesse de progression ;
- cohérence capteurs : résidu compas–gyroscope, résidu GPS–IMU (dérivée de vitesse GPS vs
  accéléromètre), résidu GPS–baromètre, qualité GPS (satellites, HDOP) ;
- actionneurs et énergie : dispersion/minimum des moteurs, saturation, chute de batterie ;
- aérodynamique : écart vitesse sol–vitesse aéroportée, angle de dérive.

### 3.4 Modèles et évaluation (`src/offcourse/models.py`)

- **Split par mission** : 70/30 stratifié par famille de mission et par classe, afin qu'aucune
  fenêtre d'une mission d'entraînement ne fuite vers le test.
- **Isolation Forest** et **autoencodeur MLP** entraînés uniquement sur les fenêtres normales
  d'entraînement ; seuil = 99ᵉ centile des scores normaux d'entraînement.
- **HistGradientBoostingClassifier** entraîné sur toutes les fenêtres étiquetées, avec pondération
  des classes ; il prédit la classe (normale ou type d'anomalie).
- Métriques : précision, rappel, F1, ROC-AUC, aire sous la courbe précision-rappel, taux de faux
  positifs, précision/rappel/F1 par classe, matrice de confusion, importance par permutation.

## 4. Résultats (graine `20261220`)

Base par défaut : **110 missions** (50 normales + 60 anomalies, 10 par classe), 21 062 ticks,
4 190 s de vol simulé, 2 283 fenêtres d'entraînement et 853 fenêtres de test (dont 106 anomalies).

| Détecteur | Précision | Rappel | F1 | ROC-AUC | Taux de faux positifs |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting (supervisé) | 0,959 | 0,887 | **0,922** | 0,995 | 0,005 |
| Autoencodeur MLP (normal seul) | 0,867 | 0,613 | 0,718 | 0,973 | 0,013 |
| Isolation Forest (normal seul) | 0,722 | 0,245 | 0,366 | 0,907 | 0,013 |

Le modèle supervisé atteint **98,0 % d'exactitude** et **0,919 de F1 macro** sur les sept classes.
Les caractéristiques les plus utiles sont l'angle de dérive cap–route, le résidu GPS–baromètre,
le saut d'indice de waypoint, le nombre de satellites GPS et la dispersion des moteurs.

Rapport complet : [`docs/report.html`](report.html) ; métriques brutes : [`docs/results.json`](results.json).

## 5. Limites et perspectives

- **Données synthétiques uniquement.** Les résultats mesurent la chaîne de traitement sur un
  simulateur ; ils ne constituent pas une validation sur des vols réels. Une campagne PX4 SITL /
  AirSim / Unreal Engine ou des logs de vol réels permettrait de valider la généralisation.
- **Modèle physique simplifié.** Le simulateur est cinématique (pas de dynamique 6-DOF complète,
  pas de modèle aérodynamique détaillé).
- **Détection hors ligne par fenêtres.** Pas de déploiement embarqué temps réel dans cette version.
- **Perspectives :** adaptateur d'import pour journaux PX4/MAVLink ou AirSim, détection en ligne,
  anomalies inconnues (open-set), fusion multi-drones, explicabilité par fenêtre.

## 6. Utilisation

```sh
pip install -e .
offcourse demo --open
offcourse simulate --out dataset
offcourse train --data dataset --model model.joblib --results results.json --report report.html
offcourse detect --model model.joblib --telemetry dataset/telemetry/<mission>.csv --json
pytest -q
```
