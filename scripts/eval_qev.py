"""Evaluate a Qev checkpoint on multi-primitive JSONL (noul/choice/score) per source and per primitive."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Qev"))
from qev.checkpoint import load_model
from qev.data import load_records


def multiclass_brier(probs: np.ndarray, y: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def top1_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    corr = (pred == y).astype(float)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        m = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(ece)


def summarize(rows_list):
    # Note: different tasks have different class counts, so compute per-item (conf, pred==y, brier)
    # and compute accuracy/macro_f1 when class space is uniform, or exact acc/brier/ece always.
    y = np.array([r["y"] for r in rows_list])
    pred = np.array([r["pred"] for r in rows_list])
    brier = float(np.mean([r["brier"] for r in rows_list]))
    conf = np.array([r["conf"] for r in rows_list])
    corr = (pred == y).astype(float)
    ece = 0.0
    for i in range(10):
        lo, hi = i / 10, (i + 1) / 10
        m = (conf >= lo) & (conf < hi if i < 9 else conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return {
        "n": len(rows_list),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "brier": round(brier, 4),
        "ece_10": round(float(ece), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B-Base")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    model, _, encoder, _ = load_model(a.checkpoint, a.device, base=a.base)
    model.eval()
    model.prefix_execution = "tree-batched"

    records, _ = load_records(a.data, a.split, training=False)
    encoded = [encoder(r) for r in records]

    by_prim = defaultdict(list)
    by_src = defaultdict(list)
    t0 = time.monotonic()

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
        for i in range(0, len(encoded), a.batch_size):
            chunk = encoded[i:i + a.batch_size]
            logits = model(chunk)
            for zs, rec in zip(logits, chunk, strict=True):
                for z, q in zip(zs, rec.record.questions, strict=True):
                    p = torch.softmax(z.float(), -1).cpu().numpy()
                    ids = [c.id for c in q.candidates]
                    y_idx = ids.index(q.label)
                    pred_idx = int(p.argmax())
                    one_hot = np.zeros_like(p)
                    one_hot[y_idx] = 1.0
                    item = {
                        "y": y_idx,
                        "pred": pred_idx,
                        "conf": float(p.max()),
                        "brier": float(np.sum((p - one_hot) ** 2)),
                    }
                    by_prim[q.type].append(item)
                    by_src[rec.record.source].append(item)

    elapsed = round(time.monotonic() - t0, 2)
    prim_res = {k: summarize(v) for k, v in sorted(by_prim.items())}
    src_res = {k: summarize(v) for k, v in sorted(by_src.items())}
    macro_src = {
        "n_sources": len(src_res),
        "accuracy": round(float(np.mean([v["accuracy"] for v in src_res.values()])), 4),
        "macro_f1": round(float(np.mean([v["macro_f1"] for v in src_res.values()])), 4),
        "brier": round(float(np.mean([v["brier"] for v in src_res.values()])), 4),
        "ece_10": round(float(np.mean([v["ece_10"] for v in src_res.values()])), 4),
    }
    res = {
        "checkpoint": str(a.checkpoint),
        "data": str(a.data),
        "split": a.split,
        "elapsed_sec": elapsed,
        "macro_across_sources": macro_src,
        "by_primitive": prim_res,
        "by_source": src_res,
    }
    txt = json.dumps(res, indent=2, ensure_ascii=False)
    print(txt)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
