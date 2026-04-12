# HammerAnalytics — Project Charter (v1.0)

## Vision
Permettre à un coach (ou à l’athlète en auto-coaching) d'extraire et de visualiser rapidement des indicateurs biomécaniques proxy du lancer de marteau à partir d’une simple vidéo smartphone. L'analyse doit être réalisée en moins de **5 minutes**, sans matériel spécialisé, pour transformer une capture brute en aide à la décision technique.

---

## Objectifs v1.0 (Mesurables)

* **O1 — Extraction & Export (Séries Temporelles)** :
    * Générer un fichier `pose_raw.npz` depuis une vidéo, incluant : `fps`, `t`, `kp_names`, `xy_px` (N,33,2), `vis` (N,33), `frame_idx`, `width/height`.
    * Produire un **CSV** et un **PNG** pour au moins un landmark (poignet droit par défaut) incluant les données brutes (*raw*), nettoyées (*clean*) et la vitesse tangentielle (`speed_px_s`).

* **O2 — Qualité & Robustesse du Signal** :
    * Gérer les occlusions via interpolation **spline** (pour les gaps ≤ 10 frames).
    * Réduire le bruit (jitter) via un filtre **Butterworth low-pass** (`filtfilt`).
    * Fournir des indicateurs de santé du signal : `nan_ratio_raw`, `max_gap_raw`, `nan_ratio_clean`.

* **O3 — Pipeline Reproductible & Qualité Code** :
    * Environnement stable sous **Python 3.11**.
    * Mise en place de tests automatisés (Unitaires, Intégration, E2E local).
    * Intégration Continue (CI) active pour le linting, le formatage et les tests sur chaque PR/Push.

---

## Périmètre du Projet

### ✅ IN (Livré en v1.0)
* **Moteur d'inférence** : Import vidéo (OpenCV) et extraction de pose via **MediaPipe Tasks**.
* **Gestion Vidéo** : Forçage manuel du FPS avec système d'avertissement.
* **Contrat de donnée** : Standardisation du fichier `pose_raw.npz`.
* **Traitement du signal** : Masquage par visibilité, interpolation et filtrage fréquentiel.
* **Reporting** : Exports CSV, graphiques PNG (wrist) et logs de qualité du signal.
* **Outillage** : Pre-commit, Ruff (lint/format), documentation technique (README).

### ❌ HORS PÉRIMÈTRE (Visions futures)
* Détection automatique des phases techniques (T1, T2, etc.).
* Tracking spécifique de l'engin (la boule).
* Analyse 3D / Multi-caméras / Calibration caméra avancée.
* Interface Graphique (GUI PySide6) — *Prévue pour le Sprint 3*.

---

## Hypothèses & Contraintes
* **Prise de vue** : Caméra monocam, athlète entièrement visible, support stable et lumière normale.
* **Nature des données** : En v1.0, les métriques sont des **proxys 2D exprimés en pixels**.

---

## Risques & Mitigations

| Risque | Impact | Stratégie de Mitigation |
| :--- | :--- | :--- |
| **Occlusions (corps caché)** | Moyen | Interpolation spline si < 10 frames + métriques de qualité avec warnings. |
| **Incohérence FPS** | Élevé | Utilisation du FPS vidéo par défaut avec option d'override manuel + logs de contrôle. |
| **Lenteur d'analyse** | Moyen | Mise en cache du fichier `pose_raw.npz` et limitation via `--max-frames` pour les tests. |

---

## Définition du Succès (Critères d'Acceptation)
1.  **Validation Technique** : La suite `pytest` passe avec succès (minimum 8 tests).
2.  **Intégrité des Données** : `extract_pose` produit un fichier `.npz` structurellement conforme.
3.  **Qualité Signal** : `process_pose` génère un CSV/PNG sans NaN (si le gap initial est inférieur au seuil maximum).
4.  **Standard de Code** : Rapport `ruff` et `pre-commit` au vert.
5.  **Documentation** : Le `README` permet une installation et une exécution complète du pipeline sans intervention externe.

---

## État de la Release
* **Version actuelle** : v0.1.0
* **Statut** : Fin de Sprint 1
* **Livrable principal** : Pipeline CLI (Vidéo -> Pose -> Analyse -> Export)