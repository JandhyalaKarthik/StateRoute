"""Trap 1 Solution: Hybrid Layer Router & Adapter for Qwen3.5 3:1 Architecture."""

from typing import List, Dict, Any
from pathlib import Path
import json


def get_layer_schedule(config_path_or_dict: Any) -> List[str]:
    """
    Parses Qwen3.5 config to identify exact layer types across all layers.
    Returns list of layer type strings: 'linear_attention' or 'full_attention'.
    """
    if isinstance(config_path_or_dict, (str, Path)):
        with open(config_path_or_dict, "r") as f:
            cfg = json.load(f)
    else:
        cfg = config_path_or_dict

    # Check for text_config or top-level layer_types
    text_cfg = cfg.get("text_config", cfg)
    layer_types = text_cfg.get("layer_types", [])

    if not layer_types:
        # Fallback to full_attention_interval if explicit layer_types omitted
        interval = text_cfg.get("full_attention_interval", 4)
        num_layers = text_cfg.get("num_hidden_layers", 32)
        layer_types = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(num_layers)
        ]

    return layer_types


def get_full_attention_indices(layer_schedule: List[str]) -> List[int]:
    """Returns the list of 0-based indices for full attention layers."""
    return [i for i, t in enumerate(layer_schedule) if t == "full_attention" or t == "self_attn"]


def get_linear_attention_indices(layer_schedule: List[str]) -> List[int]:
    """Returns the list of 0-based indices for linear attention layers."""
    return [i for i, t in enumerate(layer_schedule) if t == "linear_attention"]
