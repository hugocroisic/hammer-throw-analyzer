# Backlog Global : HammerAnalytics

---

## Sprint 1 — Base Technique (Extraction & I/O)
*Objectif : Mettre en place le socle de traitement du signal et l'extraction MediaPipe (Wrist Demo).*

- [ ] **US-S1-01 — Série temporelle + I/O**
  - Lire/écrire CSV (`t`, `x`, `y`, `valid`) + exporter PNG.
  - **DoD** : Un exemple tourne end-to-end.
- [ ] **US-S1-02 — Interpolation gaps (≤ 10 frames)**
  - Spline cubique sur les segments manquants.
  - **DoD** : Test unitaire sur série avec trous → plus de NaN sur gaps ≤ 10, gaps > 10 restent marqués.
- [ ] **US-S1-03 — Filtre Butterworth**
  - Low-pass avec cutoff Hz.
  - **DoD** : Test sur signal bruité → réduction variance haute fréquence.
- [ ] **US-S1-04 — Kinematics proxy**
  - Rayon proxy + vitesse proxy + accélération (dérivées).
  - **DoD** : Test sur trajectoire synthétique circulaire → vitesse quasi constante.
- [ ] **US-S1-05 — Smoke test MediaPipe vidéo → `pose_raw.npz`**
  - Un script tourne : `python -m hammer_analytics extract_pose --video <path> --out pose_raw.npz --fps 240`
  - **DoD** : 
    - Le fichier NPZ contient `fps`, `width`, `height`, `t`, `kp_names` (33), `xy_px` (N,33,2), `vis` (N,33).
    - N > 0 et aucune shape incohérente.
    - Un log affiche : nb frames traitées, fps utilisé, durée.

---

## Sprint 2 — Analyse Biomécanique Proxy Multi-Landmarks
*Objectif : Passer de "wrist demo" à une véritable analyse multi-points avec configuration.*
* **Durée conseillée** : 2–3 semaines (à 10h/semaine).
* **Livrable attendu** : Un pipeline CLI produisant `signals_clean.npz`, `analysis.csv` et `analysis.png` à partir de `pose_raw.npz` et d'un fichier `settings.yaml`.

### EPIC S2-A — Noms & mapping des landmarks (Fiabilité)
- [ ] **S2-A1 — Ajouter un mapping BlazePose officiel**
  - Remplacer `LANDMARK_i` par les noms réels (`RIGHT_WRIST`, `RIGHT_SHOULDER`, etc.).
  - **DoD** : `kp_names` devient une liste explicite et stable. Un test vérifie que `len(kp_names) == 33` et que les noms clés existent.
- [ ] **S2-A2 — Définir des indices constants**
  - Définir `RIGHT_WRIST`, `RIGHT_SHOULDER`, `RIGHT_HIP`, `LEFT_SHOULDER`, `LEFT_HIP`.
  - **DoD** : Création du module `core/landmarks.py` contenant ces constantes. Plus aucun "16" (ou autre index magique) en dur dans le code.

### EPIC S2-B — Traitement multi-landmarks (Industrialisation)
- [ ] **S2-B1 — Refacto fonction de nettoyage unique**
  - Implémenter `clean_landmark_xy(xy_px, vis, idx, config) -> x_clean, y_clean, quality`.
  - **DoD** : C'est une fonction pure, testable de manière isolée, utilisée par `process_pose`.
- [ ] **S2-B2 — Nettoyage global multi-points**
  - Implémenter `clean_all_landmarks(xy_px, vis, indices: list[int], config) -> dict[name -> arrays]`.
  - **DoD** : Produit un `signals_clean.npz` avec `x_clean`/`y_clean` pour chaque landmark demandé. Un test vérifie les shapes et la présence des clés.

### EPIC S2-C — Métriques biomécaniques proxy (V1.0)
- [ ] **S2-C1 — Rayon proxy**
  - Définition : `R = distance(shoulder_right, wrist_right)` en px.
  - **DoD** : Le CSV final contient la colonne `radius_px`. Test sur trajectoire synthétique simple.
- [ ] **S2-C2 — Vitesse tangentielle proxy**
  - Définition : `v = ||d(wrist)/dt||` en px/s.
  - **DoD** : Implémentation stable, gestion propre des NaN/Inf.
- [ ] **S2-C3 — X-Factor proxy (Torsion)**
  - Définition : `x_factor = angle_hips - angle_shoulders` (en degrés).
  - *Note : `angle_shoulders` = angle du vecteur (LEFT_SHOULDER → RIGHT_SHOULDER). `angle_hips` = angle du vecteur (LEFT_HIP → RIGHT_HIP).*
  - **DoD** : Le CSV contient la colonne `x_factor_deg`. Test unitaire sur des positions synthétiques (ex: épaules alignées vs hanches tournées).

### EPIC S2-D — Config & Ergonomie CLI
- [ ] **S2-D1 — Centralisation via fichier YAML**
  - Paramètres à centraliser : `visibility_threshold`, `gap_max_frames`, `butterworth_cutoff_hz`, `order`, `landmark_indices`.
  - **DoD** : `process_pose` lit `config/settings.yaml` au lieu de variables magiques dans le code.
- [ ] **S2-D2 — Ajout du mode preset CLI**
  - Ajouter l'argument CLI `--preset` (`fast` ou `robust`).
  - **DoD** : Les presets modifient les variables du YAML (ou chargent différents YAML). Log clair et visible des paramètres finaux utilisés lors du run.

### EPIC S2-E — Qualité & CI (Intégration Continue)
- [ ] **S2-E1 — Séparation des tests End-to-End**
  - Utiliser le décorateur `@pytest.mark.integration` sur les tests lourds (E2E).
  - **DoD** : `pytest -m "not integration"` passe rapidement en CI. Le test E2E complet reste lançable en local.
- [ ] **S2-E2 — Pipeline GitHub Actions**
  - Implémenter un workflow YAML basique : `ruff format --check`, `ruff check`, et `pytest` (unitaire).
  - **DoD** : Apparition d'un badge vert sur les PR / Push.