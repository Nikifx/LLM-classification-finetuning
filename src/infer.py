\
"""
Inference script: load trained DeBERTaV3 Siamese checkpoints and generate submission.csv.

Usage (Kaggle):
  python infer.py --data_dir /kaggle/input/llm-classification-finetuning --ckpt_dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from utils import build_text_fields, LABELS
from train import CFG, build_model, _import_keras_and_hub


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/llm-classification-finetuning")
    parser.add_argument("--ckpt_dir", type=str, default="outputs")
    parser.add_argument("--preset", type=str, default="deberta_v3_small_en")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    cfg = CFG(
        preset=args.preset,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        n_folds=1,  # will be overridden by number of checkpoints found
        epochs=1,
    )

    data_dir = Path(args.data_dir)
    test_path = data_dir / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Cannot find {test_path}")

    df_test = pd.read_csv(test_path)
    df_test = build_text_fields(df_test)

    ckpt_dir = Path(args.ckpt_dir)
    ckpts = sorted(ckpt_dir.glob("fold*.weights.h5"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir} (expected fold*.weights.h5)")

    cfg.n_folds = len(ckpts)
    print(f"[INFO] Found {cfg.n_folds} checkpoints -> averaging predictions.")

    _, _, tf = _import_keras_and_hub()

    x_test = {
        "prompt": df_test["prompt_text"].values,
        "response_a": df_test["response_a_text"].values,
        "response_b": df_test["response_b_text"].values,
    }
    test_ds = tf.data.Dataset.from_tensor_slices(x_test).batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE)

    preds = np.zeros((len(df_test), 3), dtype=np.float32)
    for ckpt in ckpts:
        model = build_model(cfg)
        model.load_weights(ckpt.as_posix())
        logits = model.predict(test_ds, verbose=0)
        probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
        preds += probs / cfg.n_folds

    sub = pd.DataFrame({
        "id": df_test["id"].values,
        LABELS[0]: preds[:, 0],
        LABELS[1]: preds[:, 1],
        LABELS[2]: preds[:, 2],
    })
    sub.to_csv("submission.csv", index=False)
    print("[INFO] Saved submission.csv")


if __name__ == "__main__":
    main()
