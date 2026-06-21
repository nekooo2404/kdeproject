from __future__ import annotations

"""Config facade for LocKDE.

The implementation still lives in utils.py for backward compatibility; new code
can import configuration helpers from this module while the codebase is split.
"""

from utils import ModelConfig, config_hash, file_hash, load_model_config

__all__ = ["ModelConfig", "config_hash", "file_hash", "load_model_config"]
