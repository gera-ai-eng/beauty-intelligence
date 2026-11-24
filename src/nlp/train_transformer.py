"""Fine-tune DistilBERT on the bert_subset (15k train reviews), CPU only.

Selection on val PR-AUC (average precision) per epoch, plateau rule as baseline.
Never loads the test split: threshold tuning + one-shot test evaluation live in
src/nlp/evaluate_transformer.py.

Usage (repo root):
    python -m src.nlp.train_transformer --limit 400 --epochs 1   # smoke test (~1-2 min)
    python -m src.nlp.train_transformer                          # full run (~1h20)
    python -m src.nlp.train_transformer --resume                 # continue after interruption
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import DB_PATH, SEED
from src.ml.data import load_splits

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "reports" / "transformer_selection.json"

CFG = {
    "model_name": "distilbert-base-uncased",
    "use_title": True,
    "max_len": 256,
    "batch_size": 16,
    "eval_batch_size": 64,
    "epochs": 2,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "mega_batch_factor": 50,
    "plateau_tol": 0.002,
    "seed": SEED,
}
LOG_EVERY = 50


# --------------------------------------------------------------------------- data
def load_data(limit: int | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    splits = load_splits(use_title=CFG["use_title"])
    if not isinstance(splits, dict):
        splits = dict(zip(("train", "val", "test"), splits))
    train, val = splits["train"], splits["val"]
    del splits  # test is never used here

    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        bert_ids = set(
            con.execute("SELECT review_id FROM sample_ml WHERE in_bert_subset")
            .fetchdf()["review_id"]
        )
    train = train[train["review_id"].isin(bert_ids)].reset_index(drop=True)
    val = val.reset_index(drop=True)

    if limit:
        train = train.sample(n=min(limit, len(train)), random_state=SEED).reset_index(drop=True)
        val = val.sample(n=min(limit, len(val)), random_state=SEED).reset_index(drop=True)
    return train, val


def encode(tok, texts) -> list[list[int]]:
    return tok(list(texts), truncation=True, max_length=CFG["max_len"])["input_ids"]


def collate(batch_ids: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic padding: pad to the longest sequence of the batch."""
    max_len = max(len(x) for x in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i, ids in enumerate(batch_ids):
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, : len(ids)] = 1
    return input_ids, mask


def grouped_batches(lengths: np.ndarray, batch_size: int, mega: int, rng) -> list[np.ndarray]:
    """Length-grouped batching: shuffle, sort inside mega-batches, shuffle batch order."""
    idx = rng.permutation(len(lengths))
    chunks = [idx[i : i + mega] for i in range(0, len(idx), mega)]
    idx = np.concatenate([c[np.argsort(lengths[c], kind="stable")] for c in chunks])
    batches = [idx[i : i + batch_size] for i in range(0, len(idx), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


# -------------------------------------------------------------------------- model
@torch.inference_mode()
def predict_proba(model, ids: list[list[int]], pad_id: int, batch_size: int) -> np.ndarray:
    """P(negative) for each text; batches sorted by length, original order restored."""
    model.eval()
    order = np.argsort([len(x) for x in ids], kind="stable")
    proba = np.empty(len(ids), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        b = order[start : start + batch_size]
        x, m = collate([ids[i] for i in b], pad_id)
        logits = model(input_ids=x, attention_mask=m).logits
        proba[b] = torch.softmax(logits, dim=-1)[:, 1].numpy()
    return proba


def build_optimizer(model) -> torch.optim.Optimizer:
    no_decay = ("bias", "layernorm", "layer_norm")
    params = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(k in n.lower() for k in no_decay)],
         "weight_decay": CFG["weight_decay"]},
        {"params": [p for n, p in model.named_parameters()
                    if any(k in n.lower() for k in no_decay)],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(params, lr=CFG["lr"])


def build_scheduler(optim, total_steps: int):
    warmup = max(1, int(CFG["warmup_ratio"] * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)


def select_epoch(history: list[dict], tol: float) -> dict:
    """Plateau rule (same as baseline): earliest epoch within tol of best val PR-AUC."""
    best = max(h["val_pr_auc"] for h in history)
    return min((h for h in history if h["val_pr_auc"] >= best - tol), key=lambda h: h["epoch"])


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke test on N train/val rows")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    CFG["epochs"] = args.epochs

    out_dir = ROOT / "models" / ("distilbert_smoke" if args.limit else "distilbert")
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "training_state.pt"
    transformers.logging.set_verbosity_error()
    torch.manual_seed(CFG["seed"])
    print(f"torch {torch.__version__} | threads {torch.get_num_threads()} | out {out_dir}")

    # data
    train, val = load_data(args.limit)
    tok = AutoTokenizer.from_pretrained(CFG["model_name"])
    pad_id = tok.pad_token_id
    train_ids, val_ids = encode(tok, train["text"]), encode(tok, val["text"])
    train_len = np.array([len(x) for x in train_ids])
    train_y = train["y"].to_numpy().astype(np.int64)
    val_y = val["y"].to_numpy().astype(np.int64)
    print(f"train {len(train)} ({train_y.mean():.1%} neg) | val {len(val)} ({val_y.mean():.1%} neg)")

    steps_per_epoch = int(np.ceil(len(train_ids) / CFG["batch_size"]))
    total_steps = steps_per_epoch * CFG["epochs"]

    # model / optimizer (resume-aware)
    start_epoch, history = 0, []
    state = torch.load(state_path, weights_only=False) if args.resume and state_path.exists() else None
    src = out_dir / f"epoch_{state['epoch']}" if state else CFG["model_name"]
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=2)
    optim = build_optimizer(model)
    sched = build_scheduler(optim, total_steps)
    if state:
        optim.load_state_dict(state["optim"])
        sched.load_state_dict(state["sched"])
        start_epoch, history = state["epoch"], state["history"]
        print(f"Resumed after epoch {start_epoch}")

    for epoch in range(start_epoch + 1, CFG["epochs"] + 1):
        torch.manual_seed(CFG["seed"] + epoch)  # dropout RNG, reproducible on resume
        rng = np.random.default_rng(CFG["seed"] + epoch)
        batches = grouped_batches(train_len, CFG["batch_size"],
                                  CFG["batch_size"] * CFG["mega_batch_factor"], rng)

        model.train()
        t0, running = time.perf_counter(), 0.0
        for step, b in enumerate(batches, start=1):
            x, m = collate([train_ids[i] for i in b], pad_id)
            y = torch.from_numpy(train_y[b])
            loss = model(input_ids=x, attention_mask=m, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["max_grad_norm"])
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            running += loss.item()

            if step % LOG_EVERY == 0 or step == len(batches):
                el = time.perf_counter() - t0
                eta = el / step * (len(batches) - step)
                print(f"epoch {epoch} step {step}/{len(batches)} | loss {running / step:.4f} "
                      f"| lr {sched.get_last_lr()[0]:.2e} | {el / 60:.1f} min, ETA {eta / 60:.1f} min",
                      flush=True)
        train_min = (time.perf_counter() - t0) / 60

        t1 = time.perf_counter()
        val_p = predict_proba(model, val_ids, pad_id, CFG["eval_batch_size"])
        eval_min = (time.perf_counter() - t1) / 60
        rec = {
            "epoch": epoch,
            "train_loss": running / len(batches),
            "val_pr_auc": float(average_precision_score(val_y, val_p)),
            "val_roc_auc": float(roc_auc_score(val_y, val_p)),
            "train_min": round(train_min, 1),
            "eval_min": round(eval_min, 1),
        }
        history.append(rec)
        print(f"== epoch {epoch}: val PR-AUC {rec['val_pr_auc']:.4f} | "
              f"ROC-AUC {rec['val_roc_auc']:.4f} | eval {eval_min:.1f} min", flush=True)

        ep_dir = out_dir / f"epoch_{epoch}"
        model.save_pretrained(ep_dir)
        tok.save_pretrained(ep_dir)
        np.save(ep_dir / "val_proba.npy", val_p)
        torch.save({"epoch": epoch, "optim": optim.state_dict(),
                    "sched": sched.state_dict(), "history": history}, state_path)

    # selection
    chosen = select_epoch(history, CFG["plateau_tol"])
    best_dir = out_dir / "best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(out_dir / f"epoch_{chosen['epoch']}", best_dir)

    val_p = np.load(best_dir / "val_proba.npy")
    pd.DataFrame({"review_id": val["review_id"], "y": val_y, "proba": val_p}) \
        .to_parquet(best_dir / "val_preds.parquet", index=False)

    meta = {
        "config": CFG,
        "selected_epoch": chosen["epoch"],
        "history": history,
        "n_train": len(train),
        "n_val": len(val),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
    }
    (best_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    if not args.limit:
        REPORT_PATH.write_text(json.dumps(meta, indent=2))
    print(f"\nSelected epoch {chosen['epoch']} (val PR-AUC {chosen['val_pr_auc']:.4f}) -> {best_dir}")


if __name__ == "__main__":
    main()