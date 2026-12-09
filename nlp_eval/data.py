"""Dataset construction; no benchmark content is bundled or committed."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stratified(rows, n, seed):
    """Proportional sampling, with at least one per subject when possible."""
    if not 0 <= n <= len(rows):
        raise ValueError(f'Cannot sample {n} from {len(rows)}')
    groups = defaultdict(list)
    for row in rows:
        groups[row['subject']].append(row)
    rng = random.Random(seed)
    for subject in sorted(groups):
        rng.shuffle(groups[subject])
    target = {s: n * len(g) / len(rows) for s, g in groups.items()} if rows else {}
    counts = {s: min(len(groups[s]), max(int(target[s]), int(n >= len(groups)))) for s in groups}
    while sum(counts.values()) > n:
        s = max((s for s in counts if counts[s] > int(n >= len(groups))), key=lambda s: (counts[s]-target[s], s))
        counts[s] -= 1
    while sum(counts.values()) < n:
        s = max((s for s in counts if counts[s] < len(groups[s])), key=lambda s: (target[s]-counts[s], s))
        counts[s] += 1
    return [r for s in sorted(groups) for r in groups[s][:counts[s]]]


def split_rows(rows, n_dev, seed):
    dev = {r['id'] for r in stratified(rows, n_dev, seed)}
    return [dict(r, split='dev' if r['id'] in dev else 'test') for r in rows]


def normalize_gpqa(rows, seed):
    result = []
    for i, row in enumerate(rows):
        opts = [row['Correct Answer'], *[row[f'Incorrect Answer {j}'] for j in range(1, 4)]]
        order = list(range(4))
        random.Random(seed + i).shuffle(order)
        result.append(dict(id=f'gpqa:{i}', benchmark='gpqa', subject=str(row.get('Subdomain') or row.get('High-level domain') or 'unknown'), question=row['Question'], options=[opts[j] for j in order], gold=order.index(0)))
    return result


def normalize_mmlu(rows):
    result = []
    for i, row in enumerate(rows):
        opts = list(row['options'])
        gold = int(row['answer_index'])
        if not 0 <= gold < len(opts):
            raise ValueError(f'Invalid gold for MMLU row {i}')
        if 'answer' in row and str(row['answer']).strip() != chr(65 + gold):
            raise ValueError(f'MMLU answer/index mismatch: {i}')
        result.append(dict(id=f'mmlu:{row.get("question_id", i)}', benchmark='mmlu', subject=str(row['category']), question=row['question'], options=opts, gold=gold))
    return result


def validate(rows):
    ids = set()
    for r in rows:
        if r['id'] in ids or not 2 <= len(r['options']) <= 26 or not 0 <= r['gold'] < len(r['options']):
            raise ValueError(f'Invalid or duplicate question {r["id"]}')
        if r['split'] not in ('dev', 'test') or not r['question'] or any(not str(x).strip() for x in r['options']):
            raise ValueError(f'Invalid question content {r["id"]}')
        ids.add(r['id'])


def prepare(cfg, path):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    import os
    if Path(path).exists():
        raise FileExistsError(f'{path} already exists; reuse it or choose a new run directory.')
    token = os.getenv('HF_TOKEN') or None
    api = HfApi(token=token)
    names = {'gpqa': 'Idavidrein/gpqa', 'mmlu': 'TIGER-Lab/MMLU-Pro'}
    revisions = {k: api.dataset_info(v, revision=cfg.get(k+'_revision', 'main')).sha for k,v in names.items()}
    g = load_dataset(names['gpqa'], 'gpqa_diamond', split='train', revision=revisions['gpqa'], token=token)
    m = load_dataset(names['mmlu'], split='test', revision=revisions['mmlu'], token=token)
    seed = cfg['seed']
    gpqa = normalize_gpqa(g, seed)
    if len(gpqa) != 198:
        raise ValueError(f'Expected 198 GPQA Diamond rows; got {len(gpqa)}')
    mmlu = stratified(normalize_mmlu(m), cfg['mmlu_count'], seed)
    rows = split_rows(gpqa, cfg['gpqa_dev'], seed) + split_rows(mmlu, cfg['mmlu_dev'], seed+1)
    validate(rows)
    write_json(path, {'synthetic': False, 'sources': names, 'revisions': revisions, 'seed': seed, 'digest': digest(rows), 'rows': rows})
    print(f'Saved {len(rows)} questions to {path}')
