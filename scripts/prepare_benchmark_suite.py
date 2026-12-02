"""Convert SMP2020-EWECT, ASAP (multi-question), Yelp (Score), IMDb, Rotten Tomatoes, TweetEval, and build qev4b-sentiment-mix."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys

import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Qev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qev.schema import typed_record
from prepare_sentiment_suite import clean_text, norm_key, write_qev_dataset


def build_smp2020_ewect(root: Path, *, prepared=None):
    base = root / "data/raw/smp2020_ewect/extracted/BERT_SMP2020-EWECT-main/data/clean"
    criteria = {
        "happy": "积极", "angry": "愤怒", "sad": "悲伤",
        "fear": "恐惧", "surprise": "惊奇", "neural": "无情绪",
    }
    label_alias = {"neutral": "neural", "neural": "neural", "happy": "happy",
                   "angry": "angry", "sad": "sad", "fear": "fear", "surprise": "surprise"}
    splits = {"train": [], "dev": [], "test": []}
    seen_eval = set()
    for sp, files in (
        ("dev", ["usual_eval_labeled.txt", "virus_eval_labeled.txt"]),
        ("test", ["usual_test_labeled.txt", "virus_test_labeled.txt"]),
        ("train", ["usual_train.txt", "virus_train.txt"]),
    ):
        seen_sp = set()
        for fname in files:
            rows = json.loads((base / fname).read_text(encoding="utf-8"))
            tag = "usual" if "usual" in fname else "virus"
            for r in rows:
                lbl = label_alias.get(str(r.get("label", "")).strip().lower())
                if lbl not in criteria:
                    continue
                txt = clean_text(str(r.get("content", "")), strip_emoticons=True)
                k = norm_key(txt)
                if len(txt) < 4 or not k or k in seen_sp or (sp == "train" and k in seen_eval):
                    continue
                seen_sp.add(k)
                if sp != "train":
                    seen_eval.add(k)
                splits[sp].append(typed_record(
                    {"state": txt, "questions": {"emotion": {
                        "type": "choice",
                        "instructions": "这条微博表达的主要情绪是什么？",
                        "criteria": criteria,
                        "label": lbl,
                    }}},
                    source=f"smp2020-{tag}", record_id=f"smp-{tag}-{sp}:{r['id']}", group_id=f"smp-{tag}:{r['id']}",
                ).to_dict())
    write_qev_dataset((prepared or root / "data/prepared") / "smp2020-ewect", splits,
                      {"note": "usual+virus, emoticon-stripped, leak-free"})
    return splits


def build_asap_multi(root: Path, *, prepared=None):
    raw_dir = root / "data/raw/asap/extracted/asap-master/data"
    star_criteria = ["1星（很差）", "2星（较差）", "3星（一般）", "4星（推荐）", "5星（力荐）"]
    aspect_criteria = {"-2": "未提及", "-1": "负向评价", "0": "中性评价", "1": "正向评价"}
    splits = {"train": [], "dev": [], "test": []}
    seen_eval = set()
    for sp, fname in (("dev", "dev.csv"), ("test", "test.csv"), ("train", "train.csv")):
        seen_sp = set()
        with (raw_dir / fname).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            aspects = [c for c in reader.fieldnames if "#" in c]
            for row in reader:
                txt = clean_text(row["review"], strip_emoticons=False)
                k = norm_key(txt)
                if len(txt) < 8 or not k or k in seen_sp or (sp == "train" and k in seen_eval):
                    continue
                try:
                    star_idx = str(int(round(float(row["star"]))) - 1)
                except ValueError:
                    continue
                if star_idx not in {"0", "1", "2", "3", "4"}:
                    continue
                seen_sp.add(k)
                if sp != "train":
                    seen_eval.add(k)
                qs = {
                    "overall_star": {
                        "type": "score",
                        "instructions": "请根据这条点评预测作者的 1 到 5 星总体评分。",
                        "criteria": star_criteria,
                        "label": star_idx,
                    }
                }
                # Sample up to 4 aspects (all mentioned + up to 2 unmentioned) per record to keep tree compact
                mentioned = [a for a in aspects if row[a].strip() in {"-1", "0", "1"}]
                unmentioned = [a for a in aspects if row[a].strip() == "-2"][:2]
                for a in (mentioned + unmentioned)[:6]:
                    qs[a] = {
                        "type": "choice",
                        "instructions": f"这条点评对「{a.replace('#', ' - ')}」的态度是什么？",
                        "criteria": aspect_criteria,
                        "label": row[a].strip(),
                    }
                splits[sp].append(typed_record(
                    {"state": txt, "questions": qs},
                    source="asap-dianping", record_id=f"asap-{sp}:{row['id']}", group_id=f"asap:{row['id']}",
                ).to_dict())
    write_qev_dataset((prepared or root / "data/prepared") / "asap-multi-aspect", splits,
                      {"note": "Score + multi-aspect Choice over shared state"})
    return splits


def build_yelp_score(root: Path, per_star_train: int = 20000, seed: int = 17, *, prepared=None):
    raw_dir = root / "data/raw/yelp_review_full"
    criteria = ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]
    rng = random.Random(seed)
    tr_by_lbl = defaultdict(list)
    seen_eval = set()
    te_rows = []
    for row in pq.read_table(raw_dir / "test-00000-of-00001.parquet").to_pylist():
        txt = clean_text(row["text"])
        k = norm_key(txt)
        if not k or k in seen_eval or len(txt) < 10:
            continue
        seen_eval.add(k)
        te_rows.append(typed_record(
            {"state": txt, "questions": {"rating": {
                "type": "score", "instructions": "What 1 to 5 star rating did the reviewer give?",
                "criteria": criteria, "label": str(int(row["label"])),
            }}},
            source="yelp-full", record_id=f"yelp-te:{len(te_rows)}", group_id=f"yelp-te:{len(te_rows)}",
        ).to_dict())

    seen_tr = set()
    for i, row in enumerate(pq.read_table(raw_dir / "train-00000-of-00001.parquet").to_pylist()):
        txt = clean_text(row["text"])
        k = norm_key(txt)
        if not k or k in seen_tr or k in seen_eval or len(txt) < 10:
            continue
        seen_tr.add(k)
        lbl = str(int(row["label"]))
        tr_by_lbl[lbl].append((i, txt, lbl))

    tr_all = []
    for lbl, items in sorted(tr_by_lbl.items()):
        rng.shuffle(items)
        for i, txt, l in items[:per_star_train]:
            tr_all.append(typed_record(
                {"state": txt, "questions": {"rating": {
                    "type": "score", "instructions": "What 1 to 5 star rating did the reviewer give?",
                    "criteria": criteria, "label": l,
                }}},
                source="yelp-full", record_id=f"yelp-tr:{i}", group_id=f"yelp-tr:{i}",
            ).to_dict())
    rng.shuffle(tr_all)
    rng.shuffle(te_rows)
    n_dev = 5000
    splits = {"train": tr_all, "dev": te_rows[:n_dev], "test": te_rows[n_dev:]}
    write_qev_dataset((prepared or root / "data/prepared") / "yelp-score-100k", splits,
                      {"note": "20k per star (100k train), balanced Score"})
    return splits


def build_en_binary(root: Path, name: str, files: dict[str, Path], source: str, *, prepared=None):
    criteria = {"negative": "Negative sentiment", "positive": "Positive sentiment"}
    splits = {"train": [], "dev": [], "test": []}
    seen_eval = set()
    for sp in ("dev", "test", "train"):
        p = files.get(sp)
        if not p:
            continue
        seen_sp = set()
        for i, row in enumerate(pq.read_table(p).to_pylist()):
            txt = clean_text(row["text"])
            k = norm_key(txt)
            if not k or k in seen_sp or (sp == "train" and k in seen_eval):
                continue
            seen_sp.add(k)
            if sp != "train":
                seen_eval.add(k)
            lbl = "positive" if int(row["label"]) == 1 else "negative"
            splits[sp].append(typed_record(
                {"state": txt, "questions": {"sentiment": {
                    "type": "choice", "instructions": "What is the overall sentiment of this review?",
                    "criteria": criteria, "label": lbl,
                }}},
                source=source, record_id=f"{source}-{sp}:{i}", group_id=f"{source}-{sp}:{i}",
            ).to_dict())
    if not splits["dev"] and splits["test"]:
        rng = random.Random(17)
        rng.shuffle(splits["test"])
        splits["dev"] = splits["test"][:2500]
        splits["test"] = splits["test"][2500:]
    write_qev_dataset((prepared or root / "data/prepared") / name, splits,
                      {"note": f"{source} deduplicated binary choice"})
    return splits


def build_tweeteval(root: Path, *, prepared=None):
    base = root / "data/raw/tweet_eval"
    configs = {
        "tweeteval-sentiment": ("sentiment", {"0": "negative", "1": "neutral", "2": "positive"},
                                {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"},
                                "What is the sentiment of this tweet?"),
        "tweeteval-irony": ("irony", {"0": "non_ironic", "1": "ironic"},
                            {"non_ironic": "Not ironic", "ironic": "Ironic / sarcastic"},
                            "Is this tweet ironic or sarcastic?"),
    }
    for out_name, (sub, lmap, criteria, instr) in configs.items():
        splits = {"train": [], "dev": [], "test": []}
        seen_eval = set()
        for sp, fname in (("dev", "validation-00000-of-00001.parquet"),
                          ("test", "test-00000-of-00001.parquet"),
                          ("train", "train-00000-of-00001.parquet")):
            seen_sp = set()
            for i, row in enumerate(pq.read_table(base / sub / fname).to_pylist()):
                txt = clean_text(row["text"])
                k = norm_key(txt)
                if not k or k in seen_sp or (sp == "train" and k in seen_eval):
                    continue
                seen_sp.add(k)
                if sp != "train":
                    seen_eval.add(k)
                lbl = lmap[str(int(row["label"]))]
                splits[sp].append(typed_record(
                    {"state": txt, "questions": {"task": {
                        "type": "choice", "instructions": instr, "criteria": criteria, "label": lbl,
                    }}},
                    source=out_name, record_id=f"{out_name}-{sp}:{i}", group_id=f"{out_name}-{sp}:{i}",
                ).to_dict())
        write_qev_dataset((prepared or root / "data/prepared") / out_name, splits, {"note": f"tweet_eval/{sub}"})


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_smp2020_ewect(root)
    build_asap_multi(root)
    build_yelp_score(root)
    build_en_binary(root, "imdb", {
        "train": root / "data/raw/imdb/train-00000-of-00001.parquet",
        "test": root / "data/raw/imdb/test-00000-of-00001.parquet",
    }, "imdb")
    build_en_binary(root, "rotten-tomatoes", {
        "train": root / "data/raw/rotten_tomatoes/train.parquet",
        "dev": root / "data/raw/rotten_tomatoes/validation.parquet",
        "test": root / "data/raw/rotten_tomatoes/test.parquet",
    }, "rotten-tomatoes")
    build_tweeteval(root)
