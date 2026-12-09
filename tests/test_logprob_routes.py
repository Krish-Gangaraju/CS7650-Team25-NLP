import json
from nlp_eval.data import digest, write_json
from nlp_eval.runner import Ledger, run_phase, lock_config
from logprob_setup import routed_spec


def test_logprob_manifest_enables_disabled_api_and_reuses_only_routed_records(tmp_path, monkeypatch):
    row = dict(id='q1', benchmark='mock', subject='x', question='Q?', options=['x','y'], gold=0, split='dev')
    data = {'synthetic':False, 'digest':digest([row]), 'rows':[row]}
    cfg = {'models':[dict(name='gpt-api', id='openai/gpt-4o-mini', backend='api', logprobs=False), dict(name='other',id='other',backend='api',logprobs=True)]}
    lock_config(cfg,tmp_path,data)
    write_json(tmp_path/'prompt_selection.json',{'style':'calibrated','models':['gpt-api','other']})
    write_json(tmp_path/'logprob_routes.json',{'config_digest':digest(cfg),'dataset_digest':data['digest'],'routes':{'gpt-api':'openai'}})
    ledger=Ledger(tmp_path)
    base=dict(status='ok',answer=0,confidence=.6,correct=1)
    ledger.put('run','gpt-api','calibrated','q1',base)
    ledger.put('logprobs','gpt-api','calibrated','q1',dict(base,confidence=.1))
    calls=[]
    class Mock:
        def choice_probs(self,p,n):
            calls.append(p); return [.8,.2], {'provider':'OpenAI'}
    def build(spec):
        assert spec['extra']['provider']==dict(require_parameters=True,only=['openai'],allow_fallbacks=False)
        return Mock()
    monkeypatch.setattr('nlp_eval.runner.build_backend',build)
    run_phase(cfg,data,tmp_path,['gpt-api','other'],'logprobs',workers=1)
    result=ledger.get('logprobs','gpt-api','calibrated','q1')
    assert result['confidence']==.8 and result['logprob_route']=='openai'
    assert ledger.get('run','gpt-api','calibrated','q1')==base
    run_phase(cfg,data,tmp_path,['gpt-api','other'],'logprobs',workers=1)
    assert len(calls)==1
    assert cfg['models'][0]['logprobs'] is False


def test_routed_spec_preserves_original():
    spec={'extra':{'provider':{'zdr':True}, 'seed':1}}
    updated=routed_spec(spec,'parasail')
    assert updated['extra']['provider']==dict(zdr=True,require_parameters=True,only=['parasail'],allow_fallbacks=False)
    assert spec=={'extra':{'provider':{'zdr':True},'seed':1}}
