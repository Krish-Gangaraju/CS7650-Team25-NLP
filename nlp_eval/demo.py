"""Explicit synthetic integration test. Never writes to a real experiment folder."""
import random
from pathlib import Path
from .data import digest,write_json
from .runner import Ledger,lock_config
from .analysis import analyze


def demo():
    folder=Path('runs/SYNTHETIC_TEST_ONLY')
    names=['synthetic-A','synthetic-B','synthetic-C']
    cfg={'seed':42,'k_values':[1,2,3,5,10],'bootstrap_samples':250,'ece_bins':10,'models':[{'name':m} for m in names]}
    rng=random.Random(42); rows=[]
    for b in ('demo1','demo2'):
        for i in range(60): rows.append(dict(id=f'{b}:{i}',benchmark=b,subject='invented',question=f'Synthetic test item {i}',options=['one','two','three','four'],gold=0,split='dev' if i<20 else 'test'))
    data={'synthetic':True,'digest':digest(rows),'rows':rows}
    lock_config(cfg,folder,data); write_json(folder/'dataset.json',data); write_json(folder/'prompt_selection.json',{'style':'direct','models':names})
    ledger=Ledger(folder)
    for m_idx,m in enumerate(names):
        for r in rows:
            y=int(rng.random()<(.35+.15*m_idx)); c=min(.99,max(.01,.65+.15*y-.08*m_idx+rng.uniform(-.3,.3)))
            base=dict(model=m,style='direct',id=r['id'],benchmark=r['benchmark'],split=r['split'],synthetic=True,status='ok',answer=0 if y else 1,correct=y,confidence=c)
            ledger.put('run',m,'direct',r['id'],base)
            if m_idx!=2: ledger.put('logprobs',m,'direct',r['id'],dict(base,confidence=min(.99,max(.01,c-.15))))
    analyze(cfg,data,folder,names)
    print('SYNTHETIC ONLY. Do not report as actual benchmark results.')
