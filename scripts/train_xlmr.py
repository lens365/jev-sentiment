import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/prepared/sentiment-mix'
OUT = ROOT / 'runs/baselines/xlm-r'
MODEL = ROOT / 'models/xlm-roberta-large'
OUT.mkdir(parents=True, exist_ok=True)
KINDS = ('noul', 'choice', 'score')
CLASSES = {
    'noul': ('false', 'true'),
    'choice': ('anger', 'disgust', 'fear', 'joy', 'negative', 'neutral', 'positive', 'sadness', 'surprise'),
    'score': ('0', '1', '2', '3', '4'),
}
MAX_LEN = 256
BATCH = int(os.environ.get('XLMR_BATCH', 8))
ACCUM = int(os.environ.get('XLMR_ACCUM', 4))
DEVICE = 'cuda:0'


def load(split):
    rows = [json.loads(line) for line in (DATA / f'{split}.jsonl').open(encoding='utf-8')]
    for row in rows:
        assert len(row['questions']) == 1
        q = row['questions'][0]
        assert q['type'] in KINDS and q['label'] in {c['id'] for c in q['candidates']}
        assert all(c['id'] in CLASSES[q['type']] for c in q['candidates'])
    return rows


def prompt(row):
    q = row['questions'][0]
    question = q['instructions'] + '\n' + ' | '.join(
        c['text'] for c in sorted(q['candidates'], key=lambda c: c['id']))
    return question, row['state']


class Records(Dataset):
    def __init__(self, rows, tokenizer):
        self.rows = rows
        pairs = [prompt(r) for r in rows]
        # shortcut: 长原文只保留开头，若长评指标偏低再改成首尾窗口聚合。
        self.enc = tokenizer([q for q, _ in pairs], [s for _, s in pairs],
                             truncation='only_second', max_length=MAX_LEN,
                             add_special_tokens=True, return_attention_mask=False)['input_ids']

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return i, self.enc[i]


def collate(items):
    ids, tokens = zip(*items)
    n = max(len(t) for t in tokens)
    input_ids = torch.full((len(tokens), n), 1, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for j, t in enumerate(tokens):
        input_ids[j, :len(t)] = torch.tensor(t)
        attention_mask[j, :len(t)] = 1
    return torch.tensor(ids), input_ids, attention_mask


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL, local_files_only=True)
        h = self.encoder.config.hidden_size
        self.heads = nn.ModuleDict({kind: nn.Sequential(nn.Dropout(0.1), nn.Linear(h, h),
                                   nn.Tanh(), nn.Dropout(0.1), nn.Linear(h, len(CLASSES[kind])))
                                    for kind in KINDS})

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = (hidden * attention_mask.unsqueeze(-1)).sum(1) / attention_mask.sum(1).unsqueeze(-1)
        with torch.autocast('cuda', enabled=False):
            return {kind: head(pooled.float()) for kind, head in self.heads.items()}


def loss_for_batch(outputs, rows, ids):
    losses = []
    for kind in KINDS:
        sel = [j for j, i in enumerate(ids) if rows[i]['questions'][0]['type'] == kind]
        if not sel:
            continue
        labels = torch.tensor([CLASSES[kind].index(rows[ids[j]]['questions'][0]['label'])
                               for j in sel], device=DEVICE)
        logits = outputs[kind][sel]
        mask = torch.tensor([[c in {x['id'] for x in rows[ids[j]]['questions'][0]['candidates']}
                              for c in CLASSES[kind]] for j in sel], device=DEVICE)
        logits = logits.masked_fill(~mask, -1e4)
        loss = nn.functional.cross_entropy(logits.float(), labels, reduction='none')
        if kind == 'score':
            p = logits.float().softmax(-1)
            target_cdf = (torch.arange(4, device=DEVICE)[None, :] >= labels[:, None]).float()
            rps = ((p.cumsum(-1)[:, :4] - target_cdf) ** 2).mean(-1)
            loss = loss + 0.1 * rps
        losses.append(loss.sum())
    return sum(losses) / len(ids)


def metrics(rows, probs):
    truth = np.array([r['questions'][0]['label'] for r in rows])
    pred = np.array([r['questions'][0]['candidates'][int(p.argmax())]['id'] for r, p in zip(rows, probs)])
    conf = np.array([p.max() for p in probs])
    correct = (truth == pred).astype(float)
    brier = np.mean([sum((p[j] - (c['id'] == r['questions'][0]['label'])) ** 2
                         for j, c in enumerate(r['questions'][0]['candidates']))
                     for r, p in zip(rows, probs)])
    ece = 0.0
    for i in range(10):
        mask = (conf >= i / 10) & (conf < (i + 1) / 10 if i < 9 else conf <= 1)
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return {'n': len(rows), 'accuracy': round(float(correct.mean()), 4),
            'semantic_macro_f1': round(float(f1_score(truth, pred, average='macro')), 4),
            'brier': round(float(brier), 4), 'ece_10': round(float(ece), 4)}


@torch.no_grad()
def evaluate(model, rows, records):
    model.eval()
    probs = [None] * len(rows)
    loader = DataLoader(records, batch_size=BATCH * 2, shuffle=False, collate_fn=collate)
    for ids, tokens, mask in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(tokens.to(DEVICE), mask.to(DEVICE))
        for j, i in enumerate(ids.tolist()):
            q = rows[i]['questions'][0]
            classes = CLASSES[q['type']]
            cols = [classes.index(c['id']) for c in q['candidates']]
            p = outputs[q['type']][j, cols].float().softmax(-1).cpu().numpy()
            probs[i] = p
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['source']].append(i)
    by_source = {s: metrics([rows[i] for i in ix], [probs[i] for i in ix]) for s, ix in sorted(groups.items())}
    by_primitive = {}
    for kind in KINDS:
        ix = [i for i, r in enumerate(rows) if r['questions'][0]['type'] == kind]
        by_primitive[kind] = metrics([rows[i] for i in ix], [probs[i] for i in ix])
    macro = {k: round(float(np.mean([v[k] for v in by_source.values()])), 4)
             for k in ('accuracy', 'semantic_macro_f1', 'brier', 'ece_10')}
    return {'macro_across_sources': macro, 'by_primitive': by_primitive, 'by_source': by_source}


def save(model, optimizer, step, epoch_done=False):
    tmp = OUT / 'latest.pt.tmp'
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'step': step, 'epoch_done': epoch_done}, tmp)
    tmp.replace(OUT / 'latest.pt')


def main():
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, use_fast=True)
    train = load('train')
    records = Records(train, tokenizer)
    print('tokenized', len(records), 'max_len', MAX_LEN, flush=True)
    model = Model().to(DEVICE)
    model.encoder.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW([
        {'params': model.encoder.parameters(), 'lr': 1e-5, 'base_lr': 1e-5},
        {'params': model.heads.parameters(), 'lr': 1e-4, 'base_lr': 1e-4},
    ], weight_decay=0.01, fused=True)
    loader = DataLoader(records, batch_size=BATCH, shuffle=True,
                        generator=torch.Generator().manual_seed(42), collate_fn=collate,
                        num_workers=2, pin_memory=True)
    latest = OUT / 'latest.pt'
    step = 0
    if latest.exists():
        ckpt = torch.load(latest, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        step = ckpt['step']
        if ckpt['epoch_done']:
            print('training already complete', flush=True)
        else:
            print('resuming from optimizer step', step, flush=True)
    if not latest.exists() or not ckpt['epoch_done']:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        batch_start = step * ACCUM
        for bi, (ids, tokens, mask) in enumerate(loader):
            if bi < batch_start:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(tokens.to(DEVICE), mask.to(DEVICE))
                loss = loss_for_batch(outputs, train, ids.tolist()) / ACCUM
            loss.backward()
            if (bi + 1) % ACCUM == 0 or bi + 1 == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                progress = step / max(1, len(loader) // ACCUM)
                factor = min(1.0, (step + 1) / 300) * max(0.1, 1.0 - progress)
                for group in optimizer.param_groups:
                    group['lr'] = group['base_lr'] * factor
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    print('step', step, 'microbatch', bi + 1, '/', len(loader),
                          'loss', round(float(loss.detach()) * ACCUM, 4),
                          'elapsed_s', round(time.time() - t0), flush=True)
                if step % 1000 == 0:
                    save(model, optimizer, step)
        save(model, optimizer, step, epoch_done=True)
        print('epoch complete', step, 'elapsed_s', round(time.time() - t0), flush=True)
    for split in ('dev', 'test'):
        rows = load(split)
        result = evaluate(model, rows, Records(rows, tokenizer))
        (OUT / f'{split}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(split, result['macro_across_sources'], flush=True)


if __name__ == '__main__':
    main()
