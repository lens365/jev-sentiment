"""Prepare cleaned, leak-free sentiment datasets (DMSC-balanced, Weibo-clean, ChnSentiCorp, Joint) in Qev schema."""
import csv
import hashlib
import json
import random
import re
import shutil
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Qev"))
from qev.data import file_hash, write_json
from qev.schema import typed_record

QUESTION_TEMPLATE = {
    "type": "choice",
    "instructions": "这段文本的总体情感态度是什么？",
    "criteria": {"negative": "负向评价", "positive": "正向评价"},
}
EMOTICON_RE = re.compile(r"\[[^\]\s]{1,16}\]")
WS_RE = re.compile(r"\s+")


def norm_key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().replace("\ufeff", "").split())


def clean_text(text: str, *, strip_emoticons: bool = False) -> str:
    text = text.replace("\ufeff", "")
    if strip_emoticons:
        text = EMOTICON_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def make_record(text: str, label: str, source: str, record_id: str, group_id: str, instructions: str | None = None):
    q = dict(QUESTION_TEMPLATE, label=label)
    if instructions:
        q["instructions"] = instructions
    return typed_record({"state": text, "questions": {"sentiment": q}},
                        source=source, record_id=record_id, group_id=group_id).to_dict()


def write_qev_dataset(out_dir: Path, splits: dict[str, list[dict]], meta: dict):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Leak check: train vs dev/test exact normalized text disjointness
    train_keys = {norm_key(r["state"]) for r in splits.get("train", [])}
    for sp in ("dev", "test"):
        overlap = train_keys & {norm_key(r["state"]) for r in splits.get(sp, [])}
        assert not overlap, f"{out_dir.name}: train/{sp} text overlap ({len(overlap)})"
    roles = {"train": "train", "dev": "development", "test": "test"}
    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as tmp:
        stage = Path(tmp)
        entries = {}
        report = {"splits": {}, **meta}
        for sp, rows in splits.items():
            f = stage / f"{sp}.jsonl"
            with f.open("w", encoding="utf-8") as w:
                for row in rows:
                    w.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            lbls = Counter(r["questions"][0]["label"] for r in rows)
            srcs = Counter(r["source"] for r in rows)
            entries[sp] = {"file": f.name, "role": roles[sp], "records": len(rows),
                           "questions": len(rows), "by_source": dict(srcs), "sha256": file_hash(f)}
            report["splits"][sp] = {"records": len(rows), "labels": dict(lbls), "by_source": dict(srcs)}
        write_json(stage / "manifest.json", {"schema": "qev.data.v1", "files": entries})
        write_json(stage / "split-report.json", report)
        stage.rename(out_dir)
    print(f"[OK] {out_dir}: " + ", ".join(f"{k}={v['records']}{v['labels']}" for k, v in report["splits"].items()))


def build_dmsc_balanced(root: Path, per_class_train: int = 50000, min_chars: int = 8, seed: int = 17):
    src = Path(str(Path(__file__).resolve().parents[1] / "data/prepared/dmsc-v7-film-split"))
    rng = random.Random(seed)
    by_film_cls = defaultdict(list)
    dropped_short = 0
    with (src / "train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if len(row["state"].strip()) < min_chars:
                dropped_short += 1
                continue
            lbl = row["questions"][0]["label"]
            by_film_cls[(row["group_id"], lbl)].append(row)
    # Stratified sample across 24 films for each class
    selected = []
    films = sorted({g for g, _ in by_film_cls})
    for lbl in ("negative", "positive"):
        pools = [list(by_film_cls[(g, lbl)]) for g in films]
        for p in pools:
            rng.shuffle(p)
        picked = []
        idx = 0
        while len(picked) < per_class_train:
            progressed = False
            for p in pools:
                if idx < len(p):
                    picked.append(p[idx])
                    progressed = True
                    if len(picked) >= per_class_train:
                        break
            if not progressed:
                break
            idx += 1
        assert len(picked) == per_class_train, f"insufficient {lbl}: {len(picked)}"
        selected.extend(picked)
    rng.shuffle(selected)

    def load_full(name):
        with (src / f"{name}.jsonl").open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    splits = {"train": selected, "dev": load_full("dev"), "test": load_full("test")}
    write_qev_dataset(root / "data/prepared/dmsc-balanced-clean", splits,
                      {"note": f"film-disjoint, train len>={min_chars} & 1:1 stratified",
                       "dropped_short_train": dropped_short})
    return splits


def build_weibo_clean(root: Path, min_chars: int = 6, seed: int = 17, *, prepared=None):
    csv_path = root / "data/raw/weibo/weibo_senti_100k.csv"
    first = {}
    rejected = set()
    stats = Counter()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            stats["raw"] += 1
            text = clean_text(row["review"], strip_emoticons=True)
            assert not EMOTICON_RE.search(text), f"emoticon leaked: {text}"
            if len(text) < min_chars:
                stats["too_short"] += 1
                continue
            lbl = "positive" if row["label"].strip() == "1" else "negative"
            k = norm_key(text)
            if not k:
                continue
            h = hashlib.sha256(k.encode()).digest()
            prev = first.setdefault(h, (idx, lbl, text))
            if prev[0] != idx:
                stats["duplicate"] += 1
                if prev[1] != lbl:
                    rejected.add(h)
    clean_rows = []
    for h, (idx, lbl, text) in first.items():
        if h not in rejected:
            clean_rows.append(make_record(text, lbl, "weibo-clean", f"weibo:{idx}", f"weibo:{idx}"))
    stats["conflicting_groups"] = len(rejected)
    # Stratified 80/10/10 split
    rng = random.Random(seed)
    by_lbl = defaultdict(list)
    for r in clean_rows:
        by_lbl[r["questions"][0]["label"]].append(r)
    splits = {"train": [], "dev": [], "test": []}
    for lbl, items in sorted(by_lbl.items()):
        rng.shuffle(items)
        n = len(items)
        n_dev = int(n * 0.1)
        n_test = int(n * 0.1)
        splits["dev"].extend(items[:n_dev])
        splits["test"].extend(items[n_dev:n_dev + n_test])
        splits["train"].extend(items[n_dev + n_test:])
    for sp in splits.values():
        rng.shuffle(sp)
    write_qev_dataset((prepared or root / "data/prepared") / "weibo-clean", splits,
                      {"stats": dict(stats), "min_chars": min_chars})
    return splits


def build_chnsenticorp(root: Path, *, prepared=None):
    raw_dir = root / "data/raw/chnsenticorp"
    splits = {}
    seen_eval = set()
    for sp in ("dev", "test", "train"):
        t = pq.read_table(raw_dir / f"{sp}.parquet").to_pydict()
        out = []
        seen_split = set()
        for i, (txt, lbl_int) in enumerate(zip(t["text"], t["label"])):
            txt = clean_text(txt, strip_emoticons=False)
            k = norm_key(txt)
            if not k or k in seen_split or (sp == "train" and k in seen_eval):
                continue
            seen_split.add(k)
            if sp != "train":
                seen_eval.add(k)
            lbl = "positive" if int(lbl_int) == 1 else "negative"
            out.append(make_record(txt, lbl, "chnsenticorp", f"chn-{sp}:{i}", f"chn-{sp}:{i}"))
        splits[sp] = out
    write_qev_dataset((prepared or root / "data/prepared") / "chnsenticorp", splits,
                      {"note": "deduplicated, train-vs-eval leak-free"})
    return splits


def build_joint(root: Path, dmsc: dict, weibo: dict, chn: dict, seed: int = 17):
    rng = random.Random(seed)
    def normalize_q(rows):
        out = []
        for r in rows:
            nr = json.loads(json.dumps(r))
            nr["questions"][0]["instructions"] = QUESTION_TEMPLATE["instructions"]
            out.append(nr)
        return out

    # Balance train across domains: 80k DMSC + 80k Weibo + all Chn (~9.5k)
    d_train = normalize_q(dmsc["train"])
    w_train = normalize_q(weibo["train"])
    c_train = normalize_q(chn["train"])
    rng.shuffle(d_train)
    rng.shuffle(w_train)
    # Cap Weibo train symmetrically to keep 1:1 label balance
    def take_balanced(rows, per_cls):
        pos = [r for r in rows if r["questions"][0]["label"] == "positive"][:per_cls]
        neg = [r for r in rows if r["questions"][0]["label"] == "negative"][:per_cls]
        return pos + neg

    joint_dev = normalize_q(dmsc["dev"]) + normalize_q(weibo["dev"]) + normalize_q(chn["dev"])
    joint_test = normalize_q(dmsc["test"]) + normalize_q(weibo["test"]) + normalize_q(chn["test"])
    eval_keys = {norm_key(r["state"]) for r in joint_dev + joint_test}
    d_train = [r for r in d_train if norm_key(r["state"]) not in eval_keys]
    w_train = [r for r in w_train if norm_key(r["state"]) not in eval_keys]
    c_train = [r for r in c_train if norm_key(r["state"]) not in eval_keys]
    joint_train = take_balanced(d_train, 40000) + take_balanced(w_train, 40000) + c_train
    rng.shuffle(joint_train)
    splits = {"train": joint_train, "dev": joint_dev, "test": joint_test}
    write_qev_dataset(root / "data/prepared/sentiment-joint", splits,
                      {"note": "80k DMSC (1:1) + 80k Weibo-clean (1:1) + ChnSentiCorp train"})


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    dmsc = build_dmsc_balanced(root)
    weibo = build_weibo_clean(root)
    chn = build_chnsenticorp(root)
    build_joint(root, dmsc, weibo, chn)
