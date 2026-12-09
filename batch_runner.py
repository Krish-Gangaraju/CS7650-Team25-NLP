"""Optional OpenRouter batch transport; uses the existing experiment ledger.
No paid request is submitted by plan or collect. Do not run sync on the same
model/phase while a batch is outstanding. See BATCH_README.md.
"""
import argparse
import os
from pathlib import Path
import requests
from dotenv import load_dotenv
from nlp_eval.data import read_json, write_json, validate, digest
from nlp_eval.runner import Ledger, lock_config, selected, pilot_rows
from nlp_eval.prompts import PROMPTS, prompt, parse

BATCH_MODELS = {'openai/gpt-4o-mini', 'openai/gpt-4o', 'anthropic/claude-haiku-5.5'}
FINAL = {'completed', 'failed', 'expired', 'cancelled'}


def pending_requests(cfg, data, folder, model, phase, benchmark=None, limit=None):
    if phase == 'pilot':
        rows, styles = pilot_rows(data['rows'], cfg), PROMPTS
    else:
        selection = read_json(folder / 'prompt_selection.json')
        if model['name'] not in selection['models']:
            raise ValueError('Model not in frozen pilot')
        rows, styles = data['rows'], [selection['style']]
    if benchmark:
        rows = [r for r in rows if r['benchmark'] == benchmark]
    ledger = Ledger(folder)
    try:
        entries = []
        for style in styles:
            for row in rows:
                if ledger.get(phase, model['name'], style, row['id']) is not None:
                    continue
                body = {'model': model['id'], 'messages': [{'role': 'user', 'content': prompt(row, style)}],
                        'temperature': 0, 'max_tokens': cfg['max_tokens']}
                body.update(model.get('extra', {}))
                if body['model'] != model['id'] or 'provider' in body:
                    raise ValueError('Unsupported model/provider override for batch transport')
                entries.append(({'custom_id': f'q-{len(entries)}', 'body': body},
                                {'style': style, 'qid': row['id']}))
        return entries[:limit] if limit else entries
    finally:
        ledger.db.close()


def import_results(result, state, data, folder, spec, phase):
    mapping = state['mapping']
    rows = {r['id']: r for r in data['rows']}
    seen = set()
    ledger = Ledger(folder)
    counts = {'ok': 0, 'invalid': 0, 'failed_or_missing': 0, 'already_saved': 0}
    try:
        for item in result.get('results') or []:
            cid = item.get('custom_id')
            if cid not in mapping or cid in seen:
                raise ValueError('Unexpected or duplicate batch custom_id')
            seen.add(cid)
            m = mapping[cid]
            row = rows[m['qid']]
            response = item.get('response') or {}
            body = response.get('body') or {}
            if item.get('error') or response.get('status_code') != 200 or not body.get('choices'):
                counts['failed_or_missing'] += 1
                continue
            if ledger.get(phase, spec['name'], m['style'], row['id']) is not None:
                counts['already_saved'] += 1
                continue
            ch = body['choices'][0]
            raw = (ch.get('message') or {}).get('content') or ''
            if not isinstance(raw, str):
                raw = ''
            record = {'model': spec['name'], 'model_id': spec['id'], 'style': m['style'],
                      'id': row['id'], 'benchmark': row['benchmark'], 'split': row['split'],
                      'synthetic': False, 'raw': raw,
                      'metadata': {'model_returned': body.get('model'), 'provider': body.get('provider') or result.get('provider'),
                                   'request_id': body.get('id') or response.get('request_id'),
                                   'finish_reason': ch.get('finish_reason'), 'usage': body.get('usage'),
                                   'transport': 'batch', 'batch_id': state['batch_id']}}
            try:
                answer, confidence = parse(raw, len(row['options']))
                record.update(status='ok', answer=answer, confidence=confidence, correct=int(answer == row['gold']))
            except (ValueError, TypeError, OverflowError) as exc:
                record.update(status='invalid', error=str(exc))
            ledger.put(phase, spec['name'], m['style'], row['id'], record)
            counts[record['status']] += 1
        counts['failed_or_missing'] += len(mapping) - len(seen)
        return counts
    finally:
        ledger.db.close()


def main():
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='runs/main_v3')
    p.add_argument('--config', default='config.json')
    p.add_argument('--phase', choices=['pilot', 'run'], required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--benchmark', choices=['gpqa', 'mmlu'])
    p.add_argument('--limit', type=int, help='Maximum number of missing requests to submit')
    p.add_argument('--confirm-data-use', action='store_true', help='Confirm benchmark terms and batch retention permit this use')
    p.add_argument('action', choices=['plan', 'submit', 'collect', 'recover'])
    p.add_argument('--batch-id', help='For recover only: verified ID of an uncertain submission')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    folder = Path(args.run_dir)
    cfg, data = read_json(args.config), read_json(folder / 'dataset.json')
    validate(data['rows'])
    if data['synthetic'] or digest(data['rows']) != data['digest']:
        raise ValueError('Expected verified real dataset')
    lock_config(cfg, folder, data)
    spec = selected(cfg, [args.model])[0]
    if spec['backend'] != 'api' or spec['id'] not in BATCH_MODELS:
        raise ValueError('Model not among verified batch listings')
    state_path = folder / 'batch_jobs' / f'{args.phase}-{args.model}.json'
    state = read_json(state_path) if state_path.exists() else None
    if state and (state['config_digest'] != digest(cfg) or state['dataset_digest'] != data['digest']):
        raise ValueError('Batch state does not match experiment')
    active = state and not state.get('imported')
    if args.action == 'plan':
        if active:
            print('Outstanding batch:', state.get('batch_id') or 'submission uncertain; recover first')
        entries = pending_requests(cfg, data, folder, spec, args.phase, args.benchmark, args.limit)
        print(f'{args.model}/{args.phase}: {len(entries)} missing requests in this selection; no paid calls made.')
        return
    if args.action == 'submit' and not args.confirm_data_use:
        p.error('Review dataset terms and batch retention before adding --confirm-data-use')
    key = os.environ[spec['key_env']]
    headers = {'Authorization': f'Bearer {key}'}
    url = spec['base_url'].rstrip('/') + '/batches'
    if args.action == 'submit':
        if active:
            raise RuntimeError('Existing batch not collected. Use collect; if ID missing, recover first.')
        entries = pending_requests(cfg, data, folder, spec, args.phase, args.benchmark, args.limit)
        if not entries:
            print('Nothing missing. No submission.'); return
        state = {'config_digest': digest(cfg), 'dataset_digest': data['digest'],
                 'model': spec['id'], 'mapping': {req['custom_id']: m for req, m in entries},
                 'batch_id': None, 'imported': False}
        # Persist before POST. Never automatically repeat an ambiguous paid submission.
        write_json(state_path, state)
        resp = requests.post(url, headers=headers, json={'endpoint': '/v1/chat/completions',
                             'model': spec['id'], 'requests': [req for req, _ in entries]}, timeout=90)
        if not resp.ok:
            # Retain manifest for every ambiguous server failure; a clear rejection is safe to retry.
            if resp.status_code in (400, 401, 402, 403, 404, 422, 429):
                state.update(imported=True, rejected_http=resp.status_code)
                write_json(state_path, state)
            raise RuntimeError(f'Batch submission HTTP {resp.status_code}: {resp.text[:400]}')
        obj = resp.json()
        state['batch_id'] = obj['id']
        write_json(state_path, state)
        print(f'Submitted {len(entries)} requests: {state["batch_id"]}; status={obj.get("status")}')
        return
    if not state:
        raise RuntimeError('No batch state; submit first')
    if args.action == 'recover':
        if not active or state.get('batch_id') or not args.batch_id:
            p.error('Recover requires an uncertain submission and its verified --batch-id')
        res = requests.get(url + '/' + args.batch_id, headers=headers, timeout=90)
        res.raise_for_status(); obj = res.json()
        if obj.get('model') != spec['id'] or obj.get('request_counts', {}).get('total') != len(state['mapping']):
            raise RuntimeError('Batch model or request count mismatch')
        state['batch_id'] = args.batch_id
        write_json(state_path, state)
        print('Recovered verified batch ID; run collect'); return
    if state.get('imported'):
        print('Already collected or rejected; run plan to check remaining work.'); return
    if not state.get('batch_id'):
        raise RuntimeError('Submission uncertain. Verify batch ID in OpenRouter before recover; do not resubmit blindly.')
    res = requests.get(url + '/' + state['batch_id'], headers=headers, timeout=90)
    res.raise_for_status(); obj = res.json()
    print('Batch status:', obj.get('status'), obj.get('request_counts'))
    if obj.get('status') not in FINAL or (obj.get('status') == 'completed' and obj.get('results') is None):
        print('Still processing. Run collect again later.'); return
    counts = import_results(obj, state, data, folder, spec, args.phase)
    print('Imported:', counts, 'Batch usage:', obj.get('usage'))
    state.update(imported=True, final_status=obj.get('status'), usage=obj.get('usage'), import_counts=counts)
    write_json(state_path, state)
    print('Missing requests can be submitted in another batch or finished with main.py.')


if __name__ == '__main__':
    main()
