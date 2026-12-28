"""Load operator + env config from YAML."""
from __future__ import annotations
import os, yaml
from typing import Dict, List, Tuple

def load_operators(path: str = None) -> Tuple[List[Dict], Dict]:
    if path is None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = os.path.join(root, "config", "operators.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg["operators"], cfg["env_cfg"]
