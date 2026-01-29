\
"""
Train a Siamese DeBERTaV3 preference model for Kaggle 'LLM Classification Finetuning'.

This script is designed to run both:
- in Kaggle (competition data mounted under /kaggle/input/llm-classification-finetuning)
- locally (provide --data_dir)

It trains a shared-weight DeBERTaV3 backbone on (prompt, response_a) vs (prompt, response_b)
and produces:
- fold checkpoints
- optional submission.csv (if test.csv exists)

Note: Kaggle competition submissions must be made from a Notebook,
but this script is useful for local dev / debugging.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

from utils import set_seed, build_text_fields, to_label_id, swap_augment, LABELS


def _import_keras_and_hub():
    # Keras import (works in TF-Keras and Keras 3 environments)
    try:
        import keras  # type: ignore
    except Exception:  # pragma: no cover
        from tensorflow import keras  # type: ignore

    # KerasHub (new) or KerasNLP (older) import
    try:
        import keras_hub as hub  # type: ignore
    except Exception:  # pragma: no cover
        import keras_nlp as hub  # type: ignore

    import tensorflow as tf  # type: ignore
    return keras, hub, tf


@dataclass
class CFG:
    seed: int = 42
    preset: str = "deberta_v3_small_en"
    seq_len: int = 512
    batch_size: int = 8
    lr: float = 2e-5
    epochs: int = 1
    n_folds: int = 3
    swap_aug: bool = True
    out_dir: str = "outputs"


def _load_deberta_components(hub, preset: str, seq_len: int):
    """
    Create preprocessor + backbone with fallbacks:
    - built-in preset id, e.g. "deberta_v3_small_en"
    - Kaggle model handle, e.g. "kaggle://keras/deberta_v3/keras/deberta_v3_small_en"
    """
    preset_candidates = [
        preset,
        f"kaggle://keras/deberta_v3/keras/{preset}",
    ]
    last_err = None

    for p in preset_candidates:
        try:
            # Preprocessor class name differs between keras_hub and keras_nlp.
            preproc_cls = None
            for name in ("DebertaV3TextClassifierPreprocessor", "DebertaV3Preprocessor"):
                if hasattr(hub.models, name):
                    preproc_cls = getattr(hub.models, name)
                    break
            if preproc_cls is None:
                raise RuntimeError("Cannot find DeBERTaV3 preprocessor class in hub.models")

            preprocessor = preproc_cls.from_preset(p, sequence_length=seq_len)

            backbone_cls = getattr(hub.models, "DebertaV3Backbone")
            backbone = backbone_cls.from_preset(p)
            return p, preprocessor, backbone
        except Exception as e:  # pragma: no cover
            last_err = e
            continue

    raise RuntimeError(f"Failed to load preset. Last error: {last_err}")


def _get_cls_embedding(tf, backbone_out):
    """Extract CLS embedding from backbone outputs (dict or tensor)."""
    if isinstance(backbone_out, dict):
        seq = backbone_out.get("sequence_output", None)
        if seq is None:
            # Some backbones might use different key names; fall back to the first tensor-like value.
            for v in backbone_out.values():
                seq = v
                break
        if seq is None:
            raise ValueError("Backbone output dict is empty.")
    else:
        seq = backbone_out

    # Expect shape: (batch, seq_len, hidden)
    return seq[:, 0, :]


def build_model(cfg: CFG):
    keras, hub, tf = _import_keras_and_hub()

    # Mixed precision for GPU speed (safe to ignore failures)
    try:
        if tf.config.list_physical_devices("GPU"):
            keras.mixed_precision.set_global_policy("mixed_float16")
    except Exception:
        pass

    preset_used, preprocessor, backbone = _load_deberta_components(hub, cfg.preset, cfg.seq_len)
    print(f"[INFO] Using preset: {preset_used}")

    prompt = keras.Input(shape=(), dtype=tf.string, name="prompt")
    resp_a = keras.Input(shape=(), dtype=tf.string, name="response_a")
    resp_b = keras.Input(shape=(), dtype=tf.string, name="response_b")

    # Use multi-segment packing: (prompt, response)
    x_a = preprocessor((prompt, resp_a))
    x_b = preprocessor((prompt, resp_b))

    out_a = backbone(x_a)
    out_b = backbone(x_b)

    emb_a = _get_cls_embedding(tf, out_a)
    emb_b = _get_cls_embedding(tf, out_b)

    feats = keras.layers.Concatenate()([
        emb_a,
        emb_b,
        keras.layers.Subtract()([emb_a, emb_b]),
        keras.layers.Multiply()([emb_a, emb_b]),
    ])
    feats = keras.layers.Dropout(0.2)(feats)
    feats = keras.layers.Dense(256, activation=tf.nn.gelu)(feats)
    feats = keras.layers.Dropout(0.2)(feats)
    logits = keras.layers.Dense(3, dtype="float32")(feats)

    model = keras.Model(
        inputs={"prompt": prompt, "response_a": resp_a, "response_b": resp_b},
        outputs=logits,
        name="deberta_siamese_reward_model",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(cfg.lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")],
        jit_compile=False,
    )
    return model


def make_tf_dataset(df: pd.DataFrame, y: np.ndarray | None, cfg: CFG, training: bool):
    _, _, tf = _import_keras_and_hub()
    x = {
        "prompt": df["prompt_text"].values,
        "response_a": df["response_a_text"].values,
        "response_b": df["response_b_text"].values,
    }
    if y is None:
        ds = tf.data.Dataset.from_tensor_slices(x)
    else:
        ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(8192, seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/llm-classification-finetuning")
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    cfg = CFG(out_dir=args.out_dir)
    set_seed(cfg.seed)

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    df = pd.read_csv(train_path)
    df = build_text_fields(df)
    y = to_label_id(df)

    if cfg.swap_aug:
        df, y = swap_augment(df, y, keep_original=True)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    oof_losses = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(df, y)):
        print(f"\n===== FOLD {fold+1}/{cfg.n_folds} =====")
        tr_df, va_df = df.iloc[tr_idx], df.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        model = build_model(cfg)
        train_ds = make_tf_dataset(tr_df, y_tr, cfg, training=True)
        val_ds = make_tf_dataset(va_df, y_va, cfg, training=False)

        ckpt_path = out_dir / f"fold{fold}.weights.h5"
        callbacks = []
        try:
            keras, _, _ = _import_keras_and_hub()
            callbacks = [
                keras.callbacks.ModelCheckpoint(
                    ckpt_path.as_posix(),
                    monitor="val_loss",
                    save_best_only=True,
                    save_weights_only=True,
                    mode="min",
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=1,
                    restore_best_weights=True,
                ),
            ]
        except Exception:
            pass

        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=cfg.epochs,
            verbose=1,
            callbacks=callbacks,
        )

        # Evaluate logloss on val
        val_logits = model.predict(val_ds, verbose=0)
        val_probs = np.exp(val_logits) / np.sum(np.exp(val_logits), axis=1, keepdims=True)
        loss = log_loss(y_va, val_probs, labels=[0, 1, 2])
        oof_losses.append(loss)
        print(f"[FOLD {fold}] val logloss: {loss:.5f}")

    print("\n===== DONE =====")
    print(f"Mean val logloss: {np.mean(oof_losses):.5f} +/- {np.std(oof_losses):.5f}")

    # Optional: create a submission if test.csv exists
    if test_path.exists():
        print("\n[INFO] test.csv found -> generating a submission.csv using fold averaging.")
        df_test = pd.read_csv(test_path)
        df_test = build_text_fields(df_test)

        # Rebuild datasets once; we'll predict fold-by-fold.
        _, _, tf = _import_keras_and_hub()
        x_test = {
            "prompt": df_test["prompt_text"].values,
            "response_a": df_test["response_a_text"].values,
            "response_b": df_test["response_b_text"].values,
        }
        test_ds = tf.data.Dataset.from_tensor_slices(x_test).batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)

        preds = np.zeros((len(df_test), 3), dtype=np.float32)
        for fold in range(cfg.n_folds):
            model = build_model(cfg)
            ckpt_path = Path(cfg.out_dir) / f"fold{fold}.weights.h5"
            if ckpt_path.exists():
                model.load_weights(ckpt_path.as_posix())
            logits = model.predict(test_ds, verbose=0)
            probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
            preds += probs / cfg.n_folds

        sub = pd.DataFrame({
            "id": df_test["id"].values,
            LABELS[0]: preds[:, 0],
            LABELS[1]: preds[:, 1],
            LABELS[2]: preds[:, 2],
        })
        sub_path = Path("submission.csv")
        sub.to_csv(sub_path, index=False)
        print(f"[INFO] Saved: {sub_path.resolve()}")


if __name__ == "__main__":
    main()
