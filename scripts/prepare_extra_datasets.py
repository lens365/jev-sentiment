"""Clean and convert logic-sentiment, douban-243k (Score), simplifyweibo-4moods (Choice), and NLPCC2014."""
import csv
import hashlib
import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Qev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from qev.schema import typed_record
from prepare_sentiment_suite import EMOTICON_RE, clean_text, make_record, norm_key, write_qev_dataset


def build_logic_sentiment(root: Path, *, prepared=None):
    raw_dir = root / "data/raw/chinese_logic_sentiment"
    splits = {}
    seen_eval = set()
    stats = Counter()
    for sp, fname in (("dev", "val.csv"), ("test", "test.csv"), ("train", "train.csv")):
        out = []
        seen_sp = set()
        with (raw_dir / fname).open("r", encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                if row.get("is_valid", "True").strip().lower() != "true":
                    stats["invalid"] += 1
                    continue
                txt = clean_text(row["text"], strip_emoticons=False)
                k = norm_key(txt)
                if not k or k in seen_sp or (sp == "train" and k in seen_eval):
                    stats["dedup_or_overlap"] += 1
                    continue
                seen_sp.add(k)
                if sp != "train":
                    seen_eval.add(k)
                lbl = "positive" if row["label"].strip() == "1" else "negative"
                gid = f"{row.get('type', 'unknown')}|{row.get('domain', 'unknown')}"
                out.append(make_record(txt, lbl, "chinese-logic-sentiment", f"logic-{sp}:{i}", gid))
        splits[sp] = out
    write_qev_dataset((prepared or root / "data/prepared") / "chinese-logic-sentiment", splits, {"stats": dict(stats)})


def build_douban_score(root: Path, min_chars: int = 8, seed: int = 17, *, prepared=None):
    with (root / "data/raw/douban_movie_comments/new_data.json").open("r", encoding="utf-8") as f:
        raw = json.load(f)
    pat = re.compile(r"^我给他打\s*([1-5])\s*星[，,]\s*(.*)$", re.S)
    mpat = re.compile(r'"([^"]+)"')
    criteria = ["1星（很差）", "2星（较差）", "3星（一般）", "4星（推荐）", "5星（力荐）"]

    first = {}
    rejected = set()
    stats = Counter()
    for idx, row in enumerate(raw, 1):
        m = pat.match(row["output"].strip())
        mm = mpat.search(row["instruction"])
        if not m or not mm:
            stats["unparsed"] += 1
            continue
        star_idx = str(int(m.group(1)) - 1)  # 0..4
        movie = mm.group(1).strip()
        txt = clean_text(m.group(2), strip_emoticons=False)
        if len(txt) < min_chars:
            stats["too_short"] += 1
            continue
        k = norm_key(txt)
        if not k:
            continue
        h = hashlib.sha256(k.encode()).digest()
        prev = first.setdefault(h, (idx, movie, star_idx, txt))
        if prev[0] != idx:
            stats["duplicate"] += 1
            if prev[1:3] != (movie, star_idx):
                rejected.add(h)

    by_movie = defaultdict(list)
    for h, (idx, movie, star_idx, txt) in first.items():
        if h in rejected:
            continue
        rec = typed_record(
            {"state": txt, "questions": {"rating": {
                "type": "score",
                "instructions": "请根据这条影评预测作者的 1 到 5 星评分。",
                "criteria": criteria,
                "label": star_idx,
            }}},
            source="douban-243k", record_id=f"douban:{idx}", group_id=movie,
        ).to_dict()
        by_movie[movie].append(rec)
    stats["conflicting_groups"] = len(rejected)

    movies = sorted(by_movie)
    rng = random.Random(seed)
    rng.shuffle(movies)
    n_dev = max(1, int(len(movies) * 0.1))
    n_test = max(1, int(len(movies) * 0.1))
    dev_m, test_m = set(movies[:n_dev]), set(movies[n_dev:n_dev + n_test])
    splits = {"train": [], "dev": [], "test": []}
    for m, rows in by_movie.items():
        sp = "dev" if m in dev_m else "test" if m in test_m else "train"
        splits[sp].extend(rows)
    for sp in splits.values():
        rng.shuffle(sp)
    write_qev_dataset((prepared or root / "data/prepared") / "douban-243k-score", splits,
                      {"stats": dict(stats), "movies": {"train": len(movies) - n_dev - n_test, "dev": n_dev, "test": n_test}})


def build_simplifyweibo_4moods(root: Path, min_chars: int = 6, seed: int = 17):
    label_map = {"0": "joy", "1": "anger", "2": "disgust", "3": "sadness"}
    criteria = {"joy": "喜悦", "anger": "愤怒", "disgust": "厌恶", "sadness": "低落"}
    first = {}
    rejected = set()
    stats = Counter()
    with (root / "data/raw/simplifyweibo_4_moods/simplifyweibo_4_moods.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            stats["raw"] += 1
            txt = clean_text(row["review"], strip_emoticons=True)
            assert not EMOTICON_RE.search(txt)
            if len(txt) < min_chars:
                stats["too_short"] += 1
                continue
            lbl = label_map.get(row["label"].strip())
            if not lbl:
                continue
            k = norm_key(txt)
            if not k:
                continue
            h = hashlib.sha256(k.encode()).digest()
            prev = first.setdefault(h, (idx, lbl, txt))
            if prev[0] != idx:
                stats["duplicate"] += 1
                if prev[1] != lbl:
                    rejected.add(h)
    stats["conflicting_groups"] = len(rejected)

    rng = random.Random(seed)
    by_lbl = defaultdict(list)
    for h, (idx, lbl, txt) in first.items():
        if h in rejected:
            continue
        rec = typed_record(
            {"state": txt, "questions": {"emotion": {
                "type": "choice",
                "instructions": "这条微博表达的主要情绪是什么？",
                "criteria": criteria,
                "label": lbl,
            }}},
            source="simplifyweibo-4moods", record_id=f"sw4:{idx}", group_id=f"sw4:{idx}",
        ).to_dict()
        by_lbl[lbl].append(rec)

    splits = {"train": [], "dev": [], "test": []}
    for lbl, items in sorted(by_lbl.items()):
        rng.shuffle(items)
        n_d, n_t = int(len(items) * 0.1), int(len(items) * 0.1)
        splits["dev"].extend(items[:n_d])
        splits["test"].extend(items[n_d:n_d + n_t])
        splits["train"].extend(items[n_d + n_t:])
    for sp in splits.values():
        rng.shuffle(sp)
    write_qev_dataset(root / "data/prepared/simplifyweibo-4moods", splits, {"stats": dict(stats)})


def build_nlpcc2014_emotion(root: Path, min_chars: int = 6, seed: int = 17, *, prepared=None):
    criteria = {
        "happiness": "高兴", "like": "喜欢", "sadness": "悲伤", "anger": "愤怒",
        "disgust": "厌恶", "fear": "恐惧", "surprise": "惊讶",
    }
    with zipfile.ZipFile(root / "data/raw/nlpcc2014/evtestdata1_weibo_emotion.zip") as z:
        xml_bytes = z.read("Training data for Emotion Classification.xml")
    tree = ET.fromstring(xml_bytes.decode("utf-8", errors="replace"))
    first = {}
    rejected = set()
    stats = Counter()
    for wb in tree.findall(".//weibo"):
        wid = wb.attrib.get("id", "")
        emo = wb.attrib.get("emotion-type1", "").strip().lower()
        if emo not in criteria:
            stats[f"skip_{emo or 'empty'}"] += 1
            continue
        txt = clean_text(" ".join((s.text or "").strip() for s in wb.findall("sentence")), strip_emoticons=True)
        if len(txt) < min_chars:
            stats["too_short"] += 1
            continue
        k = norm_key(txt)
        h = hashlib.sha256(k.encode()).digest()
        prev = first.setdefault(h, (wid, emo, txt))
        if prev[0] != wid:
            stats["duplicate"] += 1
            if prev[1] != emo:
                rejected.add(h)
    stats["conflicting_groups"] = len(rejected)

    rng = random.Random(seed)
    by_lbl = defaultdict(list)
    for h, (wid, emo, txt) in first.items():
        if h in rejected:
            continue
        rec = typed_record(
            {"state": txt, "questions": {"emotion": {
                "type": "choice",
                "instructions": "这条微博表达的主要情绪是什么？",
                "criteria": criteria,
                "label": emo,
            }}},
            source="nlpcc2014-weibo", record_id=f"nlpcc14:{wid}", group_id=f"nlpcc14:{wid}",
        ).to_dict()
        by_lbl[emo].append(rec)

    splits = {"train": [], "dev": [], "test": []}
    for emo, items in sorted(by_lbl.items()):
        rng.shuffle(items)
        n_d, n_t = max(1, int(len(items) * 0.1)), max(1, int(len(items) * 0.1))
        splits["dev"].extend(items[:n_d])
        splits["test"].extend(items[n_d:n_d + n_t])
        splits["train"].extend(items[n_d + n_t:])
    for sp in splits.values():
        rng.shuffle(sp)
    write_qev_dataset((prepared or root / "data/prepared") / "nlpcc2014-weibo-emotion", splits, {"stats": dict(stats)})


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    build_logic_sentiment(root)
    build_douban_score(root)
    build_simplifyweibo_4moods(root)
    build_nlpcc2014_emotion(root)
