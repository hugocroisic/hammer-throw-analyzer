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

Script qui lit une vidéo, sort keypoints + visibility + timestamps

AC: fichier .npz généré + log “N frames traitées” + pas de crash