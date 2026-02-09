# pose_raw.npz

fps: float (fps réel)

t: (N,) temps en secondes

kp_names: [ "right_shoulder", "right_wrist", "left_hip", "right_hip", "left_shoulder"]

xy_px: (N, K, 2) coordonnées pixels

vis: (N, K) visibilité/confiance (0..1)

frame_idx: (N,) index frame d’origine (optionnel)

meta: dict (source vidéo, width/height…)
