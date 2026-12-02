"""Rebuild the sentiment benchmark from local copies of its original sources."""

import argparse
import hashlib
import json
import random
import tempfile
import unicodedata
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow.parquet as pq

from prepare_sentiment_suite import build_chnsenticorp, build_weibo_clean, clean_text
from prepare_benchmark_suite import (build_asap_multi, build_en_binary, build_smp2020_ewect,
                                     build_tweeteval, build_yelp_score)
from prepare_dmsc import raw_rows
from prepare_extra_datasets import build_douban_score, build_logic_sentiment, build_nlpcc2014_emotion
from qev.data import file_hash, json_rows, write_json
from qev.schema import Record, typed_question


ROLES = {"train": "train", "dev": "development", "test": "test"}
PRIORITY = {"train": 0, "dev": 1, "test": 2}
SOURCES = {
    "weibo-clean": ("weibo", "zh"), "chnsenticorp": ("chnsenticorp", "zh"),
    "chinese-logic-sentiment": ("chinese_logic", "zh"), "douban-243k": ("douban_243k", "zh"),
    "nlpcc2014-weibo": ("nlpcc2014", "zh"), "smp2020-usual": ("smp2020_usual", "zh"),
    "smp2020-virus": ("smp2020_virus", "zh"), "asap-dianping": ("asap", "zh"),
    "yelp-full": ("yelp", "en"), "imdb": ("imdb", "en"), "rotten-tomatoes": ("rotten_tomatoes", "en"),
    "tweeteval-sentiment": ("tweeteval_sentiment", "en"), "tweeteval-irony": ("tweeteval_irony", "en"),
}
STAR_SOURCES = {"douban_243k", "douban_dmsc", "asap", "yelp"}
STAR_QUESTIONS = [
    {"type": "score", "instructions": "请根据影评预测作者的 1 到 5 星评分。",
     "criteria": [f"{i}星" for i in range(1, 6)], "label": str(i)} for i in range(5)
]
# GoEmotions authors' Ekman mapping. Neutral is retained as its own class.
EKMAN = {
    "anger": "anger annoyance disapproval", "disgust": "disgust", "fear": "fear nervousness",
    "joy": "joy amusement approval excitement gratitude love optimism relief pride admiration desire caring",
    "sadness": "sadness disappointment embarrassment grief remorse",
    "surprise": "surprise realization confusion curiosity", "neutral": "neutral",
}


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    source: str
    language: str
    split: str
    text: str
    question: dict
    film: str = ""


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if not c.isspace() and unicodedata.category(c)[0] not in "PC")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def prepare_sources(root, prepared, seed):
    build_weibo_clean(root, seed=seed, prepared=prepared)
    build_chnsenticorp(root, prepared=prepared)
    build_logic_sentiment(root, prepared=prepared)
    build_douban_score(root, seed=seed, prepared=prepared)
    build_nlpcc2014_emotion(root, seed=seed, prepared=prepared)
    build_smp2020_ewect(root, prepared=prepared)
    build_asap_multi(root, prepared=prepared)
    build_yelp_score(root, seed=seed, prepared=prepared)
    raw = root / "data/raw"
    build_en_binary(root, "imdb", {sp: raw / "imdb" / f"{sp}-00000-of-00001.parquet"
                                  for sp in ("train", "test")}, "imdb", prepared=prepared)
    build_en_binary(root, "rotten-tomatoes", {sp: raw / "rotten_tomatoes" / f"{name}.parquet"
                                             for sp, name in (("train", "train"), ("dev", "validation"),
                                                              ("test", "test"))},
                    "rotten-tomatoes", prepared=prepared)
    build_tweeteval(root, prepared=prepared)


def film_policy(csv_path, seed):
    groups = {tuple(normalized(title) for title in film) for _, film, _, _ in raw_rows(csv_path)}
    aliases = {}

    def canonical(title):
        while title in aliases:
            title = aliases[title]
        return title

    for pair in sorted(groups):
        titles = sorted({canonical(title) for title in pair if title})
        for title in titles[1:]:
            aliases[title] = titles[0]
    films = sorted({canonical(title) for pair in groups for title in pair if title},
                   key=lambda title: (digest(f"{seed}:{title}"), title))
    if len(films) < 5:
        raise ValueError("DMSC needs at least five distinct normalized films")
    holdouts = dict(zip(films[:4], ("dev", "dev", "test", "test"), strict=True))

    def assign(title):
        film = canonical(normalized(title))
        if not film:
            raise ValueError("empty normalized film title")
        bucket = digest(f"{seed}:{film}")[0] % 10
        split = "dev" if bucket == 0 else "test" if bucket == 1 else "train"
        return film, holdouts.get(film, "train" if film in known_films else split)

    known_films = set(films)
    return assign


def prepared_examples(prepared, assign_film):
    for path in sorted(prepared.glob("*/*.jsonl")):
        for row in json_rows(path):
            source, language = SOURCES[row["source"]]
            split, film = path.stem, ""
            if source == "douban_243k":
                if not normalized(row["group_id"]):
                    continue
                film, split = assign_film(row["group_id"])
            first, *extra = row["questions"]
            question = dict(first)
            if first["type"] == "score":
                question["criteria"] = [c["text"].partition(": ")[2] for c in first["candidates"]]
            if source == "asap" and extra and digest(row["id"])[0] % 3:
                item = extra[digest(row["id"])[1] % len(extra)]
                aspect = item["id"].replace("#", " - ")
                question = {"type": "noul", "axis": f"aspect:{aspect}",
                            "positive": f"这条点评提及了「{aspect}」吗？",
                            "negative": f"这条点评完全没提及「{aspect}」吗？",
                            "label": str(item["label"] != "-2").lower()}
            yield Example(row["id"], source, language, split, row["state"], question, film)


def raw_examples(root, prepared, seed, skipped):
    dmsc = root / "data/raw/dmsc/DMSC.csv"
    assign_film = film_policy(dmsc, seed)
    yield from prepared_examples(prepared, assign_film)
    for i, (cn, en), star, text in raw_rows(dmsc):
        if star not in {"1", "2", "3", "4", "5"} or len(text) < 8:
            skipped["invalid_or_short_dmsc"] += 1
            continue
        film, split = assign_film(cn if normalized(cn) else en)
        yield Example(f"dmsc:{i}", "douban_dmsc", "zh", split, clean_text(text), STAR_QUESTIONS[int(star) - 1], film)

    mapping = {label: group for group, names in EKMAN.items() for label in names.split()}
    for split, part in (("train", "train"), ("dev", "validation"), ("test", "test")):
        p = pq.ParquetFile(root / "data/raw/go_emotions" / f"{part}-00000-of-00001.parquet")
        names = json.loads(p.metadata.metadata[b"huggingface"])["info"]["features"]["labels"]["feature"]["names"]
        for batch in p.iter_batches():
            for row in batch.to_pylist():
                labels = {mapping[names[i]] for i in row["labels"]}
                if len(labels) != 1:
                    skipped["ambiguous_go_emotions"] += 1
                    continue
                question = {"type": "choice", "instructions": "Which emotion is most evident in the text?",
                            "criteria": {k: k.title() for k in EKMAN}, "label": labels.pop()}
                yield Example(f"go:{row['id']}", "go_emotions", "en", split, clean_text(row["text"]), question)


def comparable_target(q):
    if q["type"] == "score":
        return "score:stars", q["label"]
    if q["type"] == "noul":
        return q["axis"], q["label"]
    candidates = q.get("candidates")
    ids = {item["id"] for item in candidates} if candidates else set(q["criteria"])
    return ("polarity" if ids == {"positive", "negative"} else (q["instructions"], frozenset(ids))), q["label"]


def deduplicate(examples, skipped):
    pool = {}
    conflicts = set()
    alternatives = {}
    for ex in examples:
        text = normalized(ex.text)
        if not text:
            skipped["empty_normalized_text"] += 1
            continue
        key = digest(text)
        if key in conflicts:
            continue
        old = pool.setdefault(key, ex)
        if old is ex:
            continue
        skipped["duplicate_rows"] += 1
        old_axis, old_label = comparable_target(old.question)
        labels, film = alternatives.setdefault(key, ({old_axis: old_label}, old.film))
        axis, label = comparable_target(ex.question)
        film_in_train = (old.film and old.split == "train") or (ex.film and ex.split == "train")
        if (labels.setdefault(axis, label) != label or (film and ex.film and film != ex.film)
                or (film_in_train and old.split != ex.split)):
            conflicts.add(key)
            del pool[key]
            del alternatives[key]
            continue
        alternatives[key] = labels, film or ex.film
        if (bool(ex.film), PRIORITY[ex.split]) > (bool(old.film), PRIORITY[old.split]):
            pool[key] = ex
    skipped["conflicting_text_groups"] = len(conflicts)
    return pool


def render(ex, seed):
    q = ex.question
    label = q["label"]
    pick, flip = digest(f"{seed}:{ex.id}")[:2]
    if q["type"] == "noul":
        positive, negative, answer = q["positive"], q["negative"], label == "true"
    elif ex.source == "tweeteval_irony":
        positive, negative, answer = "Is this tweet ironic?", "Is this tweet meant literally?", label == "ironic"
    elif ex.source == "yelp" and pick < 105:
        positive = "Did the reviewer give at least four stars?"
        negative = "Did the reviewer give fewer than four stars?"
        answer = int(label) >= 3
    elif ex.source == "chinese_logic" or (ex.source in {"weibo", "chnsenticorp", "imdb", "rotten_tomatoes"} and pick < 128):
        positive, negative = (("这段文本表达正向评价吗？", "这段文本表达负向评价吗？") if ex.language == "zh"
                              else ("Is the overall sentiment positive?", "Is the overall sentiment negative?"))
        answer = label == "positive"
    else:
        if q["type"] != "choice" or "candidates" not in q:
            return ex
        aliases = {"happy": "joy", "happiness": "joy", "like": "positive", "angry": "anger",
                   "sad": "sadness", "neural": "neutral"}
        criteria = {aliases.get(c["id"], c["id"]): c["text"].partition(": ")[2] or c["text"]
                    for c in q["candidates"]}
        return replace(ex, question={"type": "choice", "instructions": q["instructions"],
                                     "criteria": criteria, "label": aliases.get(label, label)})
    inverted = bool(flip % 2)
    return replace(ex, question={"type": "noul", "instructions": negative if inverted else positive,
                                 "label": str(answer != inverted).lower()})


def select(pool, seed, per_cell, dev_per_source, test_per_source):
    training = defaultdict(lambda: defaultdict(list))
    evaluation = {"dev": defaultdict(list), "test": defaultdict(list)}
    for key, raw in pool.items():
        ex = render(raw, seed)
        kind = ex.question["type"]
        if kind == "score" and ex.source not in STAR_SOURCES:
            raise ValueError(f"no native star labels in {ex.source}")
        if ex.split == "train":
            star = ex.question["label"] if kind == "score" else None
            training[(ex.language, kind, star)][ex.source].append((key, ex))
        else:
            evaluation[ex.split][ex.source].append((key, ex))

    def choose(buckets, limit, rng):
        queues = deque()
        for source in sorted(buckets):
            items = sorted(buckets[source], key=lambda item: item[0])
            rng.shuffle(items)
            queues.append(iter(items))
        for _ in range(limit):
            while queues:
                queue = queues.popleft()
                item = next(queue, None)
                if item is not None:
                    queues.append(queue)
                    yield item
                    break
            else:
                break

    sizes = {cell: sum(map(len, groups.values())) for cell, groups in training.items()}
    stars = [(lang, "score", str(i)) for lang in ("zh", "en") for i in range(5)]
    other = [(lang, kind, None) for lang in ("zh", "en") for kind in ("noul", "choice")]
    quota = min(per_cell, *(5 * sizes.get(cell, 0) for cell in stars), *(sizes.get(cell, 0) for cell in other))
    quota -= quota % 5
    if not quota:
        raise ValueError("at least one language/task/rating bucket has too few usable rows")
    rng = random.Random(seed)
    splits = {"train": [], "dev": [], "test": []}
    for cell in stars + other:
        splits["train"].extend(choose(training[cell], quota // 5 if cell in stars else quota, rng))
    for split, cap in (("dev", dev_per_source), ("test", test_per_source)):
        for source, items in sorted(evaluation[split].items()):
            splits[split].extend(choose({source: items}, cap, rng))
    for rows in splits.values():
        rng.shuffle(rows)
    return splits, quota


def write_dataset(output, splits, seed, quota, skipped):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    entries, summary, film_splits = {}, {}, {}
    all_keys = set()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".sentiment-") as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split, items in splits.items():
            if not items:
                raise ValueError(f"empty {split} split")
            sources, counts = Counter(), Counter()
            path = stage / f"{split}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as out:
                for key, ex in items:
                    if key in all_keys or (ex.film and film_splits.setdefault(ex.film, split) != split):
                        raise ValueError(f"text or film split overlap for {ex.id}")
                    all_keys.add(key)
                    question = typed_question("sentiment", ex.question)
                    if question.target is None:
                        raise ValueError(f"missing target for {ex.id}")
                    record = Record(f"{ex.source}/{ex.id}", f"film:{ex.film}" if ex.film else ex.id,
                                    ex.source, ex.text, (question,))
                    out.write(json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
                    sources[ex.source] += 1
                    counts[f"{ex.language}/{question.type}"] += 1
                    if question.type == "score":
                        counts[f"{ex.language}/score/{question.label}"] += 1
            entries[split] = dict(file=path.name, role=ROLES[split], records=len(items), questions=len(items),
                                  by_source=dict(sorted(sources.items())), sha256=file_hash(path))
            summary[split] = dict(sorted(counts.items()))
        if len(splits["train"]) != 6 * quota or any(
            summary["train"].get(f"{lang}/score/{i}") != quota // 5
            for lang in ("zh", "en") for i in range(5)
        ):
            raise ValueError("training quotas or score balance violated")
        write_json(stage / "manifest.json", {"schema": "qev.data.v1", "files": entries, "seed": seed})
        write_json(stage / "split-report.json", {"seed": seed, "train_per_language_task": quota,
                                                  "dropped": dict(skipped), "counts": summary})
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps({split: item["records"] for split, item in entries.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="directory containing data/raw")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--train-per-cell", type=int, default=45000)
    parser.add_argument("--dev-per-source", type=int, default=450)
    parser.add_argument("--test-per-source", type=int, default=2000)
    args = parser.parse_args()
    if min(args.train_per_cell, args.dev_per_source, args.test_per_source) < 1:
        parser.error("caps must be positive")
    if args.out.exists():
        parser.error("output must not already exist")
    skipped = Counter()
    with tempfile.TemporaryDirectory(prefix="sentiment-sources-") as tmp:
        prepared = Path(tmp)
        prepare_sources(args.root, prepared, args.seed)
        pool = deduplicate(raw_examples(args.root, prepared, args.seed, skipped), skipped)
    splits, quota = select(pool, args.seed, args.train_per_cell, args.dev_per_source, args.test_per_source)
    write_dataset(args.out, splits, args.seed, quota, skipped)


if __name__ == "__main__":
    main()
