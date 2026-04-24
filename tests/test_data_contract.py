import numpy as np
from src.core import process_pose as process_pose_mod


def test_npz_metadata_contract(tmp_path, monkeypatch):
    """
    Vérifie que le fichier de sortie respecte le contrat de données S2-C.

    (Présence de schema_version, params, source, et clés biomécaniques)
    """
    # 1. Setup : Création d'un faux fichier d'entrée (pose_raw)
    in_npz = tmp_path / "pose_raw_mock.npz"
    out_dir = tmp_path / "exports"

    # 10 frames, 33 landmarks, 2 coordonnées (X,Y)
    t_fake = np.arange(10, dtype=np.float32) / 30.0
    xy_fake = np.ones((10, 33, 2), dtype=np.float32)
    vis_fake = np.ones((10, 33), dtype=np.float32)
    np.savez_compressed(str(in_npz), t=t_fake, fps=30.0, xy_px=xy_fake, vis=vis_fake)

    # 2. Setup : Création d'un faux fichier YAML de configuration
    dummy_config = tmp_path / "settings.yaml"
    dummy_config.write_text("""
presets:
  fast:
    vis_thr: 0.3
    gap_max: 10
    cutoff_hz: 6.0
    order: 2
    """)

    # 3. Exécution : On simule la ligne de commande
    monkeypatch.setattr(
        "sys.argv",
        [
            "process_pose",
            "--in",
            str(in_npz),
            "--out-dir",
            str(out_dir),
            "--preset",
            "fast",
            "--config",
            str(dummy_config),
        ],
    )
    rc = process_pose_mod.main()
    assert rc == 0

    # 4. Vérification du Contrat de Données
    out_npz = out_dir / "signals_clean.npz"
    assert out_npz.exists(), "Le fichier signals_clean.npz n'a pas été généré."

    data = np.load(str(out_npz), allow_pickle=True)

    # --- A. Vérification des Métadonnées ---
    assert "metadata" in data, "La clé 'metadata' est absente du contrat."
    meta = data["metadata"].item()  # .item() extrait le dictionnaire de l'array numpy

    assert meta["schema_version"] == "1.0"
    assert meta["preset"] == "fast"
    assert meta["source"] == str(in_npz)
    assert "params" in meta
    assert meta["params"]["gap_max"] == 10

    # --- B. Vérification des Formes Stables (Rétrocompatibilité) ---
    assert "t" in data
    assert "fps" in data
    assert data["t"].shape == (10,)
    assert "RIGHT_WRIST_x" in data
    assert "radius_px" in data
    assert "x_factor_deg" in data
