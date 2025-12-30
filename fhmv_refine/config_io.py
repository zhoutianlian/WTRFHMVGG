from __future__ import annotations

import json
from typing import Any, Dict, Tuple

from .config import FeatureConfig, PipelineConfig, pipeline_config_from_dict


def load_feature_engineering_config(path: str) -> Tuple[FeatureConfig, Dict[str, Any]]:
    """Load a feature-engineering JSON config.

    Supported shapes:
      1) {"feature": {...FeatureConfig fields...}, "output": {...}}
      2) {...FeatureConfig fields...}   (legacy/shortcut)
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    if not isinstance(d, dict):
        raise ValueError("Config must be a JSON object.")

    if "feature" in d:
        feature_dict = d.get("feature") or {}
        output_dict = d.get("output") or {}
    else:
        if "output" in d:
            raise ValueError("Config contains 'output' but no 'feature' section.")
        feature_dict = d
        output_dict = {}

    if not isinstance(feature_dict, dict):
        raise ValueError("'feature' must be a JSON object.")
    if not isinstance(output_dict, dict):
        raise ValueError("'output' must be a JSON object.")

    cfg = pipeline_config_from_dict({"feature": feature_dict})
    return cfg.feature, output_dict


def load_pipeline_config(path: str) -> Tuple[PipelineConfig, Dict[str, Any]]:
    """Load a pipeline JSON config (feature + model + training).

    Supported shapes:
      1) {"feature": {...}, "fhmv": {...}, "status": {...}, "training": {...}, "backtest": {...}, "output": {...}}
      2) {"feature": {...}, "output": {...}}   (feature-only)
      3) {...FeatureConfig fields...}          (legacy/shortcut)
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    if not isinstance(d, dict):
        raise ValueError("Config must be a JSON object.")

    if any(k in d for k in ("feature", "fhmv", "status", "training", "backtest")):
        out_cfg = d.get("output") or {}
        if not isinstance(out_cfg, dict):
            raise ValueError("'output' must be a JSON object.")
        cfg = pipeline_config_from_dict(d)
        return cfg, out_cfg

    # legacy: treat the whole file as FeatureConfig
    if "output" in d:
        raise ValueError("Config contains 'output' but no 'feature' section.")
    cfg = pipeline_config_from_dict({"feature": d})
    return cfg, {}
