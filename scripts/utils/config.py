from omegaconf import OmegaConf
from pathlib import Path

def load_config(config_path: Path) -> dict:
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)

    if "patients" in config and isinstance(config["patients"], str):
        patient_ids = [f"p{int(p.strip()):02}" for p in config["patients"].split(",")]
        config["patients"] = patient_ids

    return config
