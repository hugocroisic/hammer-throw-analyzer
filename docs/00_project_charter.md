# HammerAnalytics — Project Charter (v1.0)

## Vision

Un coach (parfois l'athlète est son propre coach) doit pouvoir analyser le lancer d'un de ses athlète en moins de 5 min à partir d'une simple vidéo filmée avec un smartphone. 

## Objectifs v1.0 (mesurables)

- O1: Extraire des métriques physiques (évolution de la distance épaule-poignet sur la chaine droite durant le lancer, vitesse tangentielle au niveau du poignet, différentiel hanche épaule) de la vidéo dans un fichier csv (exporte séries temporelles à dt = 1/fps, en px)
- O2: Permettre au coach de découper le jet en moins de 2 min à partir de la vidéo
- O3: Afficher des graphiques ainsi que les KPIs

## Périmètre IN v1.0

- Calculs proxy : vitesse / rayon / x-factor 2D
- Formats vidéo + import + FPS forcé
- Reconstruction (splines) + filtre (Butterworth)
- Dash : vidéo + overlay + graphes synchronisés
- Export : PNG + CSV + JSON
- Tagging manuel + raccourcis + export events JSON
- Calibration optionnelle

## Hors périmètre (v1.0)

- Analyse automatique des phases (détection auto T1/T2…)
- Tracking réel de la boule
- 3D / multi-cam / recalage caméra

## Hypothèses (techniques + usage)

- Caméra monocam, athlète entier visible, distance suffisante, stable (Angle recommandé : 3/4 entre face et profil, côté bras droit (≈ 30–60°))
- Conditions lumière “normales”
- Coach accepte de tagger manuellement

## Risques (Top 3) + mitigation

1) Risque: Occlusion
   - Mitigation: spline sur gaps ≤ 10 frames + flag qualité + fallback dernier point valide
2) Risque: Calibration imprécise
   - Mitigation: mode “px only” si pas de calibration + message “calibration locale”
3) Risque: Analyse lente
   - Mitigation: cache pose_raw.npz + worker thread + bar progress

## Définition du succès (acceptation globale)

- Robustesse signal (pas de trous de plus de 10 frames)
- Cohérence du signal : pas de NaN, pas de spikes non-physiques après filtrage, continuité respectée (contrôle via ratio P99(|a|)/P50(|a|) sur l’accélération estimée.).
- UI fluide (pas de freeze)
- Workflow complet inférieur à 5 min

## Livrable Sprint 1

"CLI qui génère courbes nettoyées + exports (PNG/CSV) à partir d’une série, et un script de preuve qui extrait une pose brute depuis une vidéo (pose_raw.npz)."
