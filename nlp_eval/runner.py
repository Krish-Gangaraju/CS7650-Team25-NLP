"""Resumable SQLite experiment ledger. Never creates synthetic predictions for a real run."""
import json
import sqlite3
import time
from pathlib import Path
from .data import digest, read_json, write_json, stratified
from .prompts import PROMPTS, prompt, choice_prompt, parse
from .backends import build_backend


class Ledger:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder/'predictions.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS records (phase TEXT, model TEXT, style TEXT, qid TEXT, payload TEXT, PRIMARY KEY(phase,model,style,qid))')
        self.db.commit()

    def get(self, phase, model, style, qid):
        row = self.db.execute('SELECT payload FROM records WHERE phase=? AND model=? AND style=? AND qid=?',(phase,model,style,qid)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, phase, model, style, qid, obj):
        self.db.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?)',(phase,model,style,qid,json.dumps(obj,ensure_ascii=False,allow_nan=False)))
        self.db.commit()

    def records(self, phase):
        return [json.loads(r[0]) for r in self.db.execute('SELECT payload FROM records WHERE phase=? ORDER BY model,style,qid',(phase,))]


def selected(cfg, names):
    specs = {m['name']:m for m in cfg['models']}
    if len(specs)!=len(cfg['models']): raise ValueError('Duplicate model names')
    if not names or len(set(names))!=len(names): raise ValueError('Specify unique model names')
    return [specs[n] for n in names]


def lock_config(cfg, folder, dataset):
    path = Path(folder)/'experiment.json'
    payload = {'config':cfg,'config_digest':digest(cfg),'dataset_digest':dataset['digest'],'synthetic':dataset['synthetic']}
    if path.exists() and read_json(path)!=payload:
        raise ValueError('Config or dataset changed. Use a new run directory to avoid mixing experiments.')
    if not path.exists(): write_json(path,payload)


def pilot_rows(rows, cfg):
    result=[]
    for i,b in enumerate(sorted({r['benchmark'] for r in rows})):
        dev=[r for r in rows if r['benchmark']==b and r['split']=='dev']
        result.extend(stratified(dev,min(len(dev),cfg['pilot_per_benchmark']),cfg['seed']+100+i))
    return result


def run_phase(cfg, dataset, folder, names, phase, limit=None, retry_invalid=False, workers=4):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    if dataset['synthetic']: raise ValueError('Real runner refuses synthetic data')
    if not 1 <= workers <= 32: raise ValueError('workers must be 1–32')
    if limit is not None and limit < 1: raise ValueError('limit must be positive')
    lock_config(cfg,folder,dataset)
    specs=selected(cfg,names)
    ledger=Ledger(folder)
    if phase=='pilot':
        rows=pilot_rows(dataset['rows'],cfg)
        styles=PROMPTS
    else:
        selection=read_json(Path(folder)/'prompt_selection.json')
        if not set(names)<=set(selection['models']): raise ValueError('Model not in frozen pilot')
        rows=dataset['rows']
        styles=[selection['style']]
    if limit: rows=rows[:limit]
    routing = None
    if phase == 'logprobs' and (Path(folder)/'logprob_routes.json').exists():
        routing = read_json(Path(folder)/'logprob_routes.json')
        if routing['config_digest'] != digest(cfg) or routing['dataset_digest'] != dataset['digest']:
            raise ValueError('Logprob routing manifest does not match the frozen experiment')
    for spec in specs:
        route = None
        if phase == 'logprobs':
            if routing is not None and spec['backend'] == 'api':
                route = routing['routes'].get(spec['name'])
                if not route:
                    print(f'logprobs {spec["name"]}: SKIPPED (no verified compatible endpoint; see logprob_routes.json)', flush=True)
                    continue
                spec = dict(spec)
                extra = dict(spec.get('extra', {}))
                extra['provider'] = dict(extra.get('provider', {}), require_parameters=True, only=[route], allow_fallbacks=False)
                spec['extra'] = extra
                print(f'logprobs {spec["name"]}: pinned provider {route}', flush=True)
            elif not spec.get('logprobs'):
                print(f'logprobs {spec["name"]}: SKIPPED (not enabled; run logprob_setup.py for API models)', flush=True)
                continue
        backend=None
        for style in styles:
            pending=[]
            for row in rows:
                old=ledger.get(phase,spec['name'],style,row['id'])
                # Old smoke-test records were collected without pinned routing. The setup
                # script backs them up; rerun them once under the verified protocol.
                if old is not None and (route is None or old.get('logprob_route') == route) and (old['status']=='ok' or not retry_invalid): continue
                base=None
                if phase=='logprobs':
                    base=ledger.get('run',spec['name'],style,row['id'])
                    if not base or base['status']!='ok': continue
                pending.append((row,base))
            if not pending: continue
            if backend is None: backend=build_backend(spec)
            def infer(item):
                row,base=item
                record={'model':spec['name'],'model_id':spec['id'],'style':style,'id':row['id'],'benchmark':row['benchmark'],'split':row['split'],'synthetic':False}
                start=time.monotonic()
                if phase=='logprobs':
                    if route is not None: record['logprob_route'] = route
                    try:
                        probs, meta=backend.choice_probs(choice_prompt(row),len(row['options']))
                        record.update(status='ok',choice_probs=probs,confidence=probs[base['answer']],answer=base['answer'],correct=base['correct'],metadata=meta)
                    except ValueError as e:
                        record.update(status='invalid',error=str(e))
                        if getattr(e, 'metadata', None) is not None: record['metadata'] = e.metadata
                else:
                    raw,meta=backend.generate(prompt(row,style),cfg['max_tokens'])
                    record.update(raw=raw,metadata=meta)
                    try:
                        answer,c=parse(raw,len(row['options']))
                        record.update(status='ok',answer=answer,confidence=c,correct=int(answer==row['gold']))
                    except (ValueError,TypeError,OverflowError) as e:
                        record.update(status='invalid',error=str(e))
                record['elapsed_seconds']=round(time.monotonic()-start,4)
                return record
            def save(record,i):
                ledger.put(phase,spec['name'],style,record['id'],record)
                if i%10==0 or i==1 or i==len(pending):
                    print(f'{phase} {spec["name"]} {style}: {i}/{len(pending)} new ({record["status"]})',flush=True)
            if spec['backend']=='api' and workers>1:
                # Small batches bound wasted calls if an account/model is misconfigured.
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for offset in range(0,len(pending),workers*2):
                        futures=[pool.submit(infer,item) for item in pending[offset:offset+workers*2]]
                        failures=[]
                        for i,future in enumerate(as_completed(futures),offset+1):
                            try: save(future.result(),i)
                            except Exception as e: failures.append(e)
                        if failures: raise RuntimeError(f'{len(failures)} calls failed in batch; successful calls saved. Resume after fixing: {failures[0]}') from failures[0]
            else:
                for i,item in enumerate(pending,1): save(infer(item),i)
        del backend
        if spec['backend']=='local':
            import gc, torch
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            if torch.backends.mps.is_available(): torch.mps.empty_cache()


def select_prompt(cfg,dataset,folder,names):
    from .metrics import metric_summary
    lock_config(cfg,folder,dataset)
    selected(cfg,names)
    ledger=Ledger(folder)
    rows=pilot_rows(dataset['rows'],cfg)
    stats=[]
    for style in PROMPTS:
        for name in sorted(names):
            records=[ledger.get('pilot',name,style,r['id']) for r in rows]
            if any(r is None for r in records): raise ValueError(f'Incomplete pilot: {name}/{style}')
            valid=[r for r in records if r['status']=='ok']
            # Brier with worst-case cost for malformed replies prevents selection by hiding errors.
            loss=sum((r['confidence']-r['correct'])**2 for r in valid)+(len(records)-len(valid))
            stats.append({'style':style,'model':name,'valid':len(valid),'total':len(records),'penalized_brier':loss/len(records),'valid_metrics':metric_summary([r['correct'] for r in valid],[r['confidence'] for r in valid],cfg['ece_bins']) if valid else None})
    scores={s:sum(r['penalized_brier'] for r in stats if r['style']==s)/len(names) for s in PROMPTS}
    best=min(PROMPTS,key=lambda s:scores[s])
    obj={'style':best,'models':sorted(names),'pilot_ids':[r['id'] for r in rows],'criterion':'mean penalized Brier on dev only; invalid loss=1','scores':scores,'details':stats}
    dest=Path(folder)/'prompt_selection.json'
    if dest.exists() and read_json(dest)!=obj: raise ValueError('Prompt frozen; start a fresh run directory to change selection.')
    write_json(dest,obj)
    print('Frozen common prompt:',best,scores)
