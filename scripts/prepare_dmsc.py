"""Prepare disjoint film splits for Qev from the original DMSC v7 CSV."""

import argparse
import csv
import hashlib
import json
import tempfile
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

from qev.data import file_hash, write_json
from qev.schema import typed_record


SOURCE = "dmsc-v7"
STARS = {"1": "negative", "2": "negative", "4": "positive", "5": "positive"}
QUESTION = {
    "type": "choice",
    "instructions": "作者对这部电影的总体态度是什么？",
    "criteria": {"negative": "负向评价", "positive": "正向评价"},
}
ROLES = {"train": "train", "dev": "development", "test": "test"}


def raw_rows(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Movie_Name_CN", "Movie_Name_EN", "Star", "Comment"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("missing DMSC fields")
        for index, row in enumerate(reader, 1):
            if None in row or any(row[field] is None for field in required):
                raise ValueError(f"malformed DMSC data row {index}")
            movie = (row["Movie_Name_CN"].strip(), row["Movie_Name_EN"].strip())
            if not all(movie):
                raise ValueError(f"missing film name in DMSC data row {index}")
            yield index, movie, row["Star"].strip(), row["Comment"].strip()


def rows(csv_path):
    for index, movie, star, text in raw_rows(csv_path):
        yield index, movie, STARS.get(star), text


def deduplicate(csv_path):
    first = {}
    counts = Counter()
    rejected = set()
    for index, movie, label, text in rows(csv_path):
        counts["raw_rows"] += 1
        key_text = "".join(unicodedata.normalize("NFKC", text).casefold().replace("\ufeff", "").split())
        if label is None or not key_text:
            continue
        counts["binary_candidates"] += 1
        digest = hashlib.sha256(key_text.encode()).digest()
        previous = first.setdefault(digest, (index, movie, label))
        if previous[0] != index:
            counts["repeated_binary_rows"] += 1
            if previous[1:] != (movie, label):
                rejected.add(digest)
    owners = bytearray(counts["raw_rows"] + 1)
    by_film = defaultdict(Counter)
    for digest, (index, movie, label) in first.items():
        if digest not in rejected:
            owners[index] = 1
            by_film[movie][label] += 1
    counts["conflicting_label_or_film_groups"] = len(rejected)
    assert sum(owners) == counts["binary_candidates"] - counts["repeated_binary_rows"] - len(rejected)
    return owners, by_film, counts


def split_films(by_film, train_target):
    total = sum(sum(counts.values()) for counts in by_film.values())
    pairs = []
    for pair in combinations(sorted(by_film), 2):
        labels = by_film[pair[0]] + by_film[pair[1]]
        if set(labels) == set(STARS.values()):
            pairs.append((frozenset(pair), sum(labels.values())))
    best = None
    for i, (dev, n_dev) in enumerate(pairs):
        for test, n_test in pairs[i + 1:]:
            train_size = total - n_dev - n_test
            if not dev.isdisjoint(test) or train_size < 1 or 2 * min(n_dev, n_test) < max(n_dev, n_test):
                continue
            rank = (abs(train_size - train_target), abs(n_dev - n_test))
            if best is None or rank < best[0]:
                best = (rank, dev, test)
    if best is None:
        raise ValueError("could not form two disjoint two-film holdouts with both classes")
    _, dev, test = best
    return {"dev": dev, "test": test, "train": set(by_film) - dev - test}


def prepare(csv_path, output, train_target):
    if output.exists():
        raise FileExistsError(output)
    owners, by_film, counts = deduplicate(csv_path)
    split_movies = split_films(by_film, train_target)
    want = {split: sum((by_film[m] for m in movies), Counter()) for split, movies in split_movies.items()}
    locations = {movie: split for split, movies in split_movies.items() for movie in movies}
    assert len(locations) == sum(map(len, split_movies.values())) == len(by_film)
    assert all(set(labels) == set(STARS.values()) for labels in want.values())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dmsc-", dir=output.parent) as temporary:
        stage = Path(temporary)
        actual = {split: Counter() for split in ROLES}
        with ExitStack() as stack:
            files = {split: stack.enter_context((stage / f"{split}.jsonl").open("w", encoding="utf-8"))
                     for split in ROLES}
            for index, movie, label, text in rows(csv_path):
                if not owners[index]:
                    continue
                split = locations[movie]
                record = typed_record(
                    {"state": text, "questions": {"sentiment": {**QUESTION, "label": label}}},
                    source=SOURCE, record_id=f"{SOURCE}:{index}", group_id=" / ".join(movie),
                )
                files[split].write(json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
                actual[split][label] += 1
        assert actual == want and sum(sum(labels.values()) for labels in actual.values()) == sum(owners)
        entries = {}
        for split, role in ROLES.items():
            file = stage / f"{split}.jsonl"
            size = sum(actual[split].values())
            entries[split] = {"file": file.name, "role": role, "records": size, "questions": size,
                              "by_source": {SOURCE: size}, "sha256": file_hash(file)}
        report = {
            "input": str(csv_path), "input_sha256": file_hash(csv_path), "train_target": train_target,
            "counts": dict(counts),
            "splits": {split: {"labels": actual[split], "films": sorted(split_movies[split])} for split in ROLES},
        }
        write_json(stage / "manifest.json", {"schema": "qev.data.v1", "files": entries,
                                            "split_policy": "disjoint movies, two per holdout",
                                            "deduplication": "NFKC, casefold, remove whitespace and BOM"})
        write_json(stage / "split-report.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-target", type=int, default=1_500_000)
    args = parser.parse_args()
    print(json.dumps(prepare(args.csv, args.output, args.train_target), ensure_ascii=False, indent=2))
