"""Loading of saved models/metadata (no retraining needed when the app starts)."""
import json
from functools import lru_cache

import joblib

from .config import MODELS_DIR


def metadata_path(task):
    return MODELS_DIR / task / "metadata.json"


def is_trained(task):
    return metadata_path(task).exists()


@lru_cache(maxsize=None)
def load_metadata(task):
    with open(metadata_path(task), encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_model(task, name):
    meta = load_metadata(task)
    return joblib.load(MODELS_DIR / task / meta["models"][name]["file"])


def model_names(task):
    return list(load_metadata(task)["models"])


def default_model(task):
    return load_metadata(task)["selected_model"]
