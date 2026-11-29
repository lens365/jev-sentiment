import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/prepared/sentiment-mix'
OUT = ROOT / 'runs/baselines/tfidf_logreg'
OUT.mkdir(parents=True, exist_ok=True)

def load(split):
    rows = [json.loads(s) for s in (DATA / f'{split}.jsonl').open(encoding='utf-8')]
    for r in rows:
        q = r['questions'][0]
        assert len(r['questions']) == 1 and q['label'] in {c['id'] for c in q['candidates']}
    texts = [r['state'] + '\n' + r['questions'][0]['instructions'] + '\n' +
             ' | '.join(c['text'] for c in sorted(r['questions'][0]['candidates'], key=lambda c: c['id']))
             for r in rows]
    return rows, texts

def metrics(rows, probs):
    y = np.array([r['questions'][0]['label'] for r in rows])
    pred = np.array([r['questions'][0]['candidates'][int(p.argmax())]['id'] for r, p in zip(rows, probs)])
    conf = np.array([p.max() for p in probs])
    corr = (y == pred).astype(float)
    brier = np.mean([sum((p[j] - (c['id'] == r['questions'][0]['label'])) ** 2
                         for j, c in enumerate(r['questions'][0]['candidates']))
                     for r, p in zip(rows, probs)])
    ece = sum((m.mean() * abs(conf[m].mean() - corr[m].mean())) for i in range(10)
              if (m := (conf >= i / 10) & (conf < (i + 1) / 10 if i < 9 else conf <= 1)).any())
    return {'n': len(rows), 'accuracy': round(float(accuracy_score(y, pred)), 4),
            'semantic_macro_f1': round(float(f1_score(y, pred, average='macro')), 4),
            'brier': round(float(brier), 4), 'ece_10': round(float(ece), 4)}

def summarize(rows, probs):
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[r['source']].append(i)
    by_source = {s: metrics([rows[i] for i in ids], [probs[i] for i in ids]) for s, ids in sorted(groups.items())}
    macro = {k: round(float(np.mean([m[k] for m in by_source.values()])), 4)
             for k in ('accuracy', 'semantic_macro_f1', 'brier', 'ece_10')}
    by_type = {}
    for kind in ('noul', 'choice', 'score'):
        ids = [i for i, r in enumerate(rows) if r['questions'][0]['type'] == kind]
        by_type[kind] = metrics([rows[i] for i in ids], [probs[i] for i in ids])
    return {'macro_across_sources': macro, 'by_primitive': by_type, 'by_source': by_source}

train, texts = load('train')
print('loaded train', len(train), flush=True)
t0 = time.time()
vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(1, 4), max_features=100000,
                      min_df=3, sublinear_tf=True, dtype=np.float32)
x = vec.fit_transform(texts)
print('vectorized', x.shape, round(time.time()-t0, 1), flush=True)
del texts
models = {}
for kind in ('noul', 'choice', 'score'):
    ids = [i for i, r in enumerate(train) if r['questions'][0]['type'] == kind]
    labels = [train[i]['questions'][0]['label'] for i in ids]
    model = LogisticRegression(C=1.0, max_iter=300, tol=1e-3, solver='lbfgs')
    model.fit(x[ids], labels)
    models[kind] = model
    print('trained', kind, len(ids), list(model.classes_), 'iterations', model.n_iter_.tolist(),
          round(time.time()-t0, 1), flush=True)
del x, train
dump({'vectorizer': vec, 'models': models}, OUT / 'model.joblib')

report = {'model': 'TF-IDF char_wb 1-4 (100k) + LogisticRegression', 'train_split': 'train'}
for split in ('dev', 'test'):
    rows, texts = load(split)
    x = vec.transform(texts)
    probs = [None] * len(rows)
    for kind, model in models.items():
        ids = [i for i, r in enumerate(rows) if r['questions'][0]['type'] == kind]
        raw = model.predict_proba(x[ids])
        lookup = {c: j for j, c in enumerate(model.classes_)}
        for i, p in zip(ids, raw):
            choices = [c['id'] for c in rows[i]['questions'][0]['candidates']]
            assert all(c in lookup for c in choices)
            p = p[[lookup[c] for c in choices]]
            probs[i] = p / p.sum()
    report[split] = summarize(rows, probs)
    print(split, report[split]['macro_across_sources'], round(time.time()-t0, 1), flush=True)
    (OUT / f'{split}.json').write_text(json.dumps(report[split], ensure_ascii=False, indent=2) + '\n')
(OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
