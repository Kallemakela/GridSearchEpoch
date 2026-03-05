import yaml
from pathlib import Path

from .utils import deep_merge_dicts


config = None


def load_config():
    global config
    config_dir = Path(__file__).parent.parent / "config"
    with open(config_dir / "config.yaml", "r") as file:
        global_config = yaml.safe_load(file)
        if global_config is None:
            global_config = {}
    try:
        with open(config_dir / "config_local.yaml", "r") as file:
            local_config = yaml.safe_load(file)
    except:
        local_config = {}
    config = deep_merge_dicts(global_config, local_config)
    return config


def get_config():
    if config is None:
        load_config()
    return config


def get_path_from_config(path_key):
    """Get a path from config with relative path handling.

    If the config value starts with './', it's treated as relative to the project root. Otherwise, it's treated as an absolute path.
    """
    path_str = get_config().get(path_key)
    if path_str is None:
        return None
    if path_str.startswith("./"):
        project_root = Path(__file__).parent.parent
        return project_root / path_str[2:]
    path_str = str(Path(path_str).expanduser())
    return Path(path_str)
