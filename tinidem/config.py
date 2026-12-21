"""Settings for the downloaders: only a cache folder for downloaded tiles.

The cache defaults to ./cache in the current directory; set TINIDEM_CACHE to put it elsewhere.
"""
import os
from pathlib import Path


def cache_dir() -> Path:
    return Path(os.environ.get("TINIDEM_CACHE", "cache")).resolve()


def get_config() -> dict:
    return {"paths": {"downloads": str(cache_dir()), "local_data": {}}, "api_keys": {}}
