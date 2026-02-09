# Backlog

US-S1-01 — Série temporelle + I/O

Lire/écrire CSV (t, x, y, valid) + exporter PNG

AC: un exemple tourne end-to-end

US-S1-02 — Interpolation gaps (≤10 frames)

Spline cubique sur segments manquants

AC: test unitaire sur série avec trous → plus de NaN sur gaps ≤10, gaps >10 restent marqués

US-S1-03 — Filtre Butterworth

Low-pass avec cutoff Hz

AC: test sur signal bruité → réduction variance haute fréquence

US-S1-04 — Kinematics proxy

Rayon proxy + vitesse proxy + accélération (dérivées)

AC: test sur trajectoire synthétique circulaire → vitesse quasi constante

US-S1-05 — Smoke test MediaPipe vidéo → pose_raw.npz

un script tourne : python -m hammer_analytics extract_pose --video <path> --out pose_raw.npz --fps 240

le fichier NPZ contient fps, width, height, t, kp_names (33), xy_px (N,33,2), vis (N,33)

N > 0 et aucune shape incohérente

un log affiche : nb frames traitées, fps utilisé, durée