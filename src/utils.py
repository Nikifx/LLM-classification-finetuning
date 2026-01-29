\
"""
Utility functions for Kaggle competition: LLM Classification Finetuning.

Goal: given prompt + 2 responses, predict winner_model_a / winner_model_b / tie.
This file focuses on robust parsing of prompt/response columns (they may be stored
as JSON-like lists of chat messages) and simple preprocessing helpers.
"""

from __future__ import annotations

import ast
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


LABELS = ["winner_model_a", "winner_model_b", "winner_tie"]


def set_seed(seed: int = 42) -> None:
    """Set seeds for Python, NumPy (and TF if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf  # type: ignore
        tf.random.set_seed(seed)
    except Exception:
        pass


def _try_parse_json_or_literal(s: str) -> Any:
    """Try to parse a string as JSON or Python literal (safe)."""
    s = s.strip()
    if not s:
        return ""
    if not (s.startswith("[") or s.startswith("{")):
        return s

    # Try json first (fast for proper JSON), then literal_eval for python-ish strings.
    for fn in (json.loads, ast.literal_eval):
        try:
            return fn(s)
        except Exception:
            continue
    return s  # fallback: return raw string


def flatten_chat(obj: Any) -> str:
    """
    Convert chat-like structures into plain text.

    Supports:
    - string
    - list of dicts with keys like {"role": "...", "content": "..."}
    - dict with "content"
    - other nested structures -> JSON string
    """
    if obj is None:
        return ""
    if isinstance(obj, float) and np.isnan(obj):
        return ""
    if isinstance(obj, str):
        parsed = _try_parse_json_or_literal(obj)
        if parsed is obj:
            return obj
        return flatten_chat(parsed)

    if isinstance(obj, dict):
        if "content" in obj:
            return str(obj.get("content", ""))
        # Sometimes dict has {"text": "..."} or similar.
        for k in ("text", "value", "message"):
            if k in obj:
                return str(obj.get(k, ""))
        return json.dumps(obj, ensure_ascii=False)

    if isinstance(obj, (list, tuple)):
        parts: List[str] = []
        for item in obj:
            if isinstance(item, dict):
                role = item.get("role", "")
                content = item.get("content", "")
                if role:
                    parts.append(f"{role}: {content}")
                else:
                    parts.append(str(content))
            else:
                parts.append(str(item))
        return "\n".join([p for p in parts if p is not None])

    return str(obj)


def build_text_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build clean text columns:
    - prompt_text
    - response_a_text
    - response_b_text
    """
    df = df.copy()
    df["prompt_text"] = df["prompt"].apply(flatten_chat)
    df["response_a_text"] = df["response_a"].apply(flatten_chat)
    df["response_b_text"] = df["response_b"].apply(flatten_chat)
    return df


def to_label_id(df: pd.DataFrame) -> np.ndarray:
    """
    Convert one-hot winner columns -> integer label:
    0 = A, 1 = B, 2 = tie
    """
    if all(c in df.columns for c in LABELS):
        y = df[LABELS].values.argmax(axis=1).astype("int64")
        return y
    raise ValueError(f"Expected winner columns {LABELS} in dataframe.")


def swap_augment(
    df: pd.DataFrame,
    y: np.ndarray,
    keep_original: bool = True,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Duplicate dataset with A/B swapped to reduce position bias.
    Label mapping: 0<->1, 2 stays 2.
    """
    df2 = df.copy()
    df2["response_a_text"], df2["response_b_text"] = df["response_b_text"].values, df["response_a_text"].values

    y2 = y.copy()
    y2 = np.where(y2 == 0, 1, y2)
    y2 = np.where(y == 1, 0, y2)  # use original y for second replacement

    if keep_original:
        out_df = pd.concat([df, df2], axis=0, ignore_index=True)
        out_y = np.concatenate([y, y2], axis=0)
    else:
        out_df = df2
        out_y = y2
    return out_df, out_y
