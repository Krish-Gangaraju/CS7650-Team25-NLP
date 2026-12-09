"""Verify all eight exact model IDs; freeze compatible logprob routes only."""
import argparse
import os
import sqlite3
from pathlib import Path

import requests
from dotenv import load_dotenv
from nlp_eval.backends import APIBackend, normalized_top_logprobs
from nlp_eval.data import read_json, write_json, digest, validate
from nlp_eval.prompts import choice_prompt

# Providers that returned usable distributions in the user's first diagnostic.
PREFERRED = {'llama-api': 'coreweave', 'llama70-api': 'parasail',
             'gpt-api': 'openai', 'gpt4o-api': 'openai'}


def catalog(spec):
    url = spec['base_url'].rstrip('/') + '/models/' + spec['id'] + '/endpoints'
    response = requests.get(url, headers={'Authorization': 'Bearer ' + os.environ[spec['key_env']]}, timeout=30)
    response.raise_for_status()
    endpoints = response.json()['data']['endpoints']
    return sorted({e['tag'] for e in endpoints if e.get('tag') and
                   {'logprobs', 'top_logprobs'} <= set(e.get('supported_parameters') or [])})


def routed_spec(spec, route):
    spec = dict(spec)
    extra = dict(spec.get('extra', {}))
    extra['provider'] = dict(extra.get('provider', {}), require_parameters=True, only=[route], allow_fallbacks=False)
    spec['extra'] = extra
    return spec


def probe(spec, route, questions):
    backend = APIBackend(routed_spec(spec, route))
    results = []
    for row in questions:
        try:
            choice, meta = backend.request(choice_prompt(row), 1, True)
            entries = (choice.get('logprobs') or {}).get('content') or []
            top = (entries[0].get('top_logprobs') or []) if entries else []
            result = {'benchmark': row['benchmark'], 'provider': meta.get('provider'),
                      'qid': row['id'], 'top_tokens': len(top), 'usage': meta.get('usage'),
                      'request_id': meta.get('request_id'), 'complete_labels': False}
            if top:
                try:
                    normalized_top_logprobs(top, len(row['options']))
                    result['complete_labels'] = True
                except ValueError:
                    pass
            print(f'  {route}/{row["benchmark"]}: {len(top)} top tokens; complete labels={result["complete_labels"]}', flush=True)
        except RuntimeError as exc:
            # A routing 404 is technical evidence. Account, credit, or other failures
            # are not evidence of model incompatibility; stop instead of excluding it.
            if 'API HTTP 404:' not in str(exc):
                raise
            result = {'benchmark': row['benchmark'], 'qid': row['id'], 'top_tokens': 0, 'error': str(exc)}
            print(f'  {route}/{row["benchmark"]}: HTTP 404', flush=True)
        results.append(result)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='runs/main_v3')
    p.add_argument('--config', default='config.json')
    args = p.parse_args()
    load_dotenv('.env')
    folder = Path(args.run_dir)
    cfg = read_json(args.config)
    data = read_json(folder/'dataset.json')
    validate(data['rows'])
    if data['synthetic'] or digest(data['rows']) != data['digest']:
        raise ValueError('Expected verified real dataset')
    if read_json(folder/'experiment.json') != {'config':cfg, 'config_digest':digest(cfg), 'dataset_digest':data['digest'], 'synthetic':False}:
        raise ValueError('Frozen configuration differs')
    selected = read_json(folder/'prompt_selection.json')['models']
    specs = [s for s in cfg['models'] if s['name'] in selected and s['backend']=='api']
    dest = folder/'logprob_routes.json'
    if dest.exists():
        old = read_json(dest)
        if old['config_digest'] != digest(cfg) or old['dataset_digest'] != data['digest']:
            raise ValueError('Existing routing manifest differs')
        print('Existing frozen routes:', old['routes'])
        print('No additional API calls made.')
        return
    # Use dev questions only; routing is chosen by availability, not accuracy.
    questions = []
    for benchmark in sorted({r['benchmark'] for r in data['rows']}):
        questions.append(next(r for r in data['rows'] if r['benchmark']==benchmark and r['split']=='dev'))
    routes, details = {}, {}
    for spec in specs:
        name = spec['name']
        print(f'CHECKING {name}', flush=True)
        candidates = catalog(spec)
        preferred = PREFERRED.get(name)
        if preferred:
            # Prior observed endpoint remains a candidate even if catalog metadata lags.
            candidates = [preferred] + [c for c in candidates if c != preferred]
        details[name] = {'model_id':spec['id'], 'candidates':candidates, 'probes':{}}
        if not candidates:
            print('  No endpoint advertises both logprobs and top_logprobs.', flush=True)
        # Bound preflight spending; report any untested alternatives explicitly.
        for route in candidates[:3]:
            results = probe(spec, route, questions)
            details[name]['probes'][route] = results
            if all(r['top_tokens'] > 0 for r in results):
                routes[name] = route
                break
        if name not in routes:
            print('  No verified route' + (' (additional candidates remain untested)' if len(candidates)>3 else ''), flush=True)
    if not routes:
        raise RuntimeError('No verified routes; no manifest written')
    backup = folder/'predictions.before_logprob_routing.sqlite'
    if not (folder/'predictions.sqlite').is_file():
        raise FileNotFoundError('Missing predictions database')
    if not backup.exists():
        with sqlite3.connect(folder/'predictions.sqlite') as src, sqlite3.connect(backup) as dst:
            src.backup(dst)
    write_json(dest, {'config_digest':digest(cfg), 'dataset_digest':data['digest'], 'routes':routes, 'details':details})
    print('Frozen logprob routes:', routes, flush=True)
    print(f'{len(routes)}/{len(specs)} API models verified. Existing predictions unchanged.', flush=True)


if __name__ == '__main__':
    main()
