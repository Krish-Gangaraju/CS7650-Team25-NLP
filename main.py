"""Command-line entry point. Run `python main.py --help`."""
import argparse
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from nlp_eval.data import read_json, prepare, digest, validate
from nlp_eval.runner import run_phase, select_prompt


def main():
    load_dotenv()
    p=argparse.ArgumentParser(description='Team 25 confidence-aware evaluation')
    p.add_argument('--config',default='config.json'); p.add_argument('--run-dir',default='runs/main')
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('prepare'); sub.add_parser('list-models'); sub.add_parser('demo')
    for cmd in ('pilot','select-prompt','run','logprobs','analyze'):
        s=sub.add_parser(cmd); s.add_argument('--models',nargs='+',required=True)
        if cmd in ('pilot','run','logprobs'):
            s.add_argument('--limit',type=int,help='First N rows (resume without this option for full run)'); s.add_argument('--retry-invalid',action='store_true'); s.add_argument('--workers',type=int,default=4,help='Concurrent API requests per model; local inference stays sequential')
        if cmd=='analyze': s.add_argument('--allow-partial',action='store_true')
    args=p.parse_args(); cfg=read_json(args.config); folder=Path(args.run_dir); datafile=folder/'dataset.json'
    if args.cmd=='list-models':
        import requests
        r=requests.get('https://openrouter.ai/api/v1/models',timeout=30); r.raise_for_status()
        for m in r.json()['data']:
            print(m['id'],json.dumps(m.get('pricing',{})))
        return
    if args.cmd=='demo':
        from nlp_eval.demo import demo
        demo(); return
    if args.cmd=='prepare': prepare(cfg,datafile); return
    data=read_json(datafile); validate(data['rows'])
    if digest(data['rows'])!=data['digest']: raise ValueError('Dataset checksum mismatch')
    if data['synthetic']: raise ValueError('Use demo command for synthetic tests only')
    if args.cmd=='select-prompt': select_prompt(cfg,data,folder,args.models)
    elif args.cmd=='analyze':
        from nlp_eval.analysis import analyze
        analyze(cfg,data,folder,args.models,args.allow_partial)
    else: run_phase(cfg,data,folder,args.models,args.cmd,args.limit,args.retry_invalid,args.workers)

if __name__=='__main__': main()
