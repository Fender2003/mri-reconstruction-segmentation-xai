from pathlib import Path

import yaml


def load_config(config_path="configs/config.yaml"):
    """
    Load the project YAML configuration.
    """

    config_path = Path(config_path)

    with config_path.open("r") as file:
        config = yaml.safe_load(file)

    return config