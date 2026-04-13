from pathlib import Path

import yaml


def load_preset(yaml_path: str, preset_name: str) -> dict:
    """Charge les paramètres de traitement depuis un fichier YAML selon un preset donné."""
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {yaml_path}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if "presets" not in data or preset_name not in data["presets"]:
        raise ValueError(f"Preset '{preset_name}' introuvable dans {yaml_path}")

    return data["presets"][preset_name]
