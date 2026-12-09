"""Reuse recorded selected-prompt development predictions without API calls."""
import argparse
import copy
import sqlite3
from pathlib import Path
from nlp_eval.data import read_json, digest, validate
from nlp_eval.runner import Ledger, pilot_rows


def reuse(folder, cfg, data):
    if data['synthetic'] or digest(data['rows']) != data['digest']:
        raise ValueError('Expected verified real dataset')
    validate(data['rows'])
    lock = read_json(folder / 'experiment.json')
    if lock != {'config': cfg, 'config_digest': digest(cfg), 'dataset_digest': data['digest'], 'synthetic': False}:
        raise ValueError('Frozen experiment configuration differs')
    selection = read_json(folder / 'prompt_selection.json')
    rows = pilot_rows(data['rows'], cfg)
    if selection['pilot_ids'] != [r['id'] for r in rows]:
        raise ValueError('Frozen pilot question IDs differ')
    specs = {m['name']: m for m in cfg['models']}
    if not (folder / 'predictions.sqlite').is_file():
        raise FileNotFoundError('Missing experiment database')
    ledger = Ledger(folder)
    style = selection['style']
    # Validate every source before changing any records.
    pending = []
    existing = 0
    for name in selection['models']:
        for row in rows:
            qid = row['id']
            source = ledger.get('pilot', name, style, qid)
            if row['split'] != 'dev' or source is None or source.get('split') != 'dev' or source.get('synthetic') is not False or source.get('model_id') != specs[name]['id'] or source.get('id') != qid or source.get('model') != name or source.get('style') != style or source.get('benchmark') != row['benchmark'] or source.get('status') not in ('ok','invalid'):
                raise ValueError(f'Missing or inconsistent pilot record: {name}/{qid}')
            if source['status'] == 'ok' and (not 0 <= source['answer'] < len(row['options']) or source['correct'] != int(source['answer'] == row['gold']) or not 0 <= source['confidence'] <= 1):
                raise ValueError(f'Inconsistent valid prediction: {name}/{qid}')
            if ledger.get('run', name, style, qid) is not None:
                existing += 1
                continue
            target = copy.deepcopy(source)
            target['reused_from'] = {'phase': 'pilot', 'model': name, 'style': style, 'qid': qid}
            # The original record retains API cost/usage; do not count it twice in analysis/usage.csv.
            if target.get('metadata'):
                target['metadata'].pop('usage', None)
            target.pop('elapsed_seconds', None)
            pending.append((name, qid, target))
    if pending:
        backup = folder / 'predictions.before_pilot_reuse.sqlite'
        if not backup.exists():
            with sqlite3.connect(backup) as dest:
                ledger.db.backup(dest)
        import json
        with ledger.db:
            ledger.db.executemany('INSERT INTO records VALUES (?,?,?,?,?)', [('run', name, style, qid, json.dumps(obj, ensure_ascii=False, allow_nan=False)) for name, qid, obj in pending])
    ledger.db.close()
    print(f'Reused {len(pending)} pilot records; {existing} already present; 0 API calls.')
    return len(pending)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='runs/main_v3')
    p.add_argument('--config', default='config.json')
    a = p.parse_args()
    folder = Path(a.run_dir)
    reuse(folder, read_json(a.config), read_json(folder / 'dataset.json'))


if __name__ == '__main__':
    main()
