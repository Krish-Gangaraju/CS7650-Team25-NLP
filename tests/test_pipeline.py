import math
import numpy as np
import pytest
from nlp_eval.data import normalize_gpqa, normalize_mmlu, stratified, split_rows, digest, validate
from nlp_eval.prompts import parse, prompt
from nlp_eval.metrics import score, metric_summary, theoretical_threshold, choose_threshold, policy, paired_ci, fit_calibrator
from nlp_eval.backends import normalized_top_logprobs
from nlp_eval.runner import Ledger, lock_config, run_phase, select_prompt


def test_gpqa_shuffle_preserves_gold():
    row={'Question':'q','Correct Answer':'correct','Incorrect Answer 1':'x','Incorrect Answer 2':'y','Incorrect Answer 3':'z'}
    r=normalize_gpqa([row],42)[0]
    assert r['options'][r['gold']]=='correct'
    assert r==normalize_gpqa([row],42)[0]


def test_mmlu_validation():
    row={'question_id':8,'question':'q','options':['x','y'],'answer_index':1,'answer':'B','category':'math'}
    assert normalize_mmlu([row])[0]['gold']==1
    with pytest.raises(ValueError): normalize_mmlu([dict(row,answer='A')])


def test_stratified_and_disjoint():
    rows=[{'id':str(i),'subject':str(i%3)} for i in range(30)]
    assert len(stratified(rows,10,42))==10
    assert len({r['subject'] for r in stratified(rows,10,42)})==3
    s=split_rows(rows,8,42)
    assert sum(r['split']=='dev' for r in s)==8
    assert s==split_rows(rows,8,42)


@pytest.mark.parametrize('raw,answer,confidence',[('{"answer":"A","confidence":75}',0,.75),('```json\n{"answer":"b","confidence":"100%"}\n```',1,1),('Answer: C\nConfidence: 0%',2,0),('{"answer":"D","confidence":1}',3,.01)])
def test_parser(raw,answer,confidence):
    assert parse(raw,4)==(answer,confidence)


@pytest.mark.parametrize('raw',['I think A', '{"answer":"E","confidence":80}', '{"answer":"A","confidence":101}', '{"answer":"A","confidence":true}', '{"answer":"A","confidence":"NaN"}', '{"answer":"A"}'])
def test_parser_invalid(raw):
    with pytest.raises((ValueError,TypeError)): parse(raw,4)


def test_scores_and_gaming():
    y=[1,0,0]; c=[.9,.8,.1]
    np.testing.assert_allclose(score(y,c,1),y)
    np.testing.assert_allclose(score(y,c,3),[1,-1.6,-.2])
    np.testing.assert_allclose(score(y,[0,0,0],10),y)
    np.testing.assert_allclose(score(y,c,3,'fixed'),[1,-2,-2])


def test_metrics():
    s=metric_summary([0,1],[0,1]); assert s['ece']==0 and s['brier']==0 and s['auroc']==1
    s=metric_summary([0,1],[.5,.5]); assert s['ece']==0 and s['brier']==.25 and s['auroc']==.5
    assert metric_summary([1,1],[1,1])['auroc'] is None


def test_thresholds():
    assert theoretical_threshold(1,'asymmetric')==0
    assert theoretical_threshold(3,'asymmetric')==.5
    assert theoretical_threshold(5,'fixed')==.8
    t=choose_threshold([0,1],[.2,.9],3,'fixed'); assert t==.9
    assert policy([0,1],[.2,.9],3,'fixed',t)['utility']==.5
    p=policy([1,0],[1,0],3,'fixed',np.nextafter(1.,2.)); assert p['coverage']==0 and p['selective_accuracy'] is None


def test_bootstrap():
    assert paired_ci([1,2],[0,1],100)==(1,1,1)


def test_calibrators():
    for m in ('platt','temperature'):
        fn,info=fit_calibrator([0,0,1,1],[.2,.3,.7,.9],m)
        p=fn(np.array([0,.5,1])); assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert info
    assert fit_calibrator([1,1],[.5,.9],'platt')==(None,None)


def test_logprobs_no_missing_labels():
    top=[{'token':' A','logprob':math.log(.2)},{'token':'B','logprob':math.log(.3)},{'token':'A','logprob':math.log(.1)}]
    np.testing.assert_allclose(normalized_top_logprobs(top,2),[.5,.5])
    with pytest.raises(ValueError): normalized_top_logprobs(top,3)


def test_resume_and_frozen_config(tmp_path,monkeypatch):
    rows=[dict(id=f'q{i}',benchmark='mock',subject='x',question='Question',options=['first','second'],gold=0,split='dev' if i<2 else 'test') for i in range(4)]
    data={'synthetic':False,'digest':digest(rows),'rows':rows}
    cfg={'seed':1,'pilot_per_benchmark':2,'max_tokens':20,'ece_bins':10,'models':[dict(name='mock',id='mock',backend='api',logprobs=True)]}
    calls=[]
    class Mock:
        def generate(self,p,t):
            calls.append(p); return '{"answer":"A","confidence":75}',{}
        def choice_probs(self,p,n): return [.8,.2],{}
    monkeypatch.setattr('nlp_eval.runner.build_backend',lambda spec:Mock())
    run_phase(cfg,data,tmp_path,['mock'],'pilot'); assert len(calls)==6
    run_phase(cfg,data,tmp_path,['mock'],'pilot'); assert len(calls)==6
    select_prompt(cfg,data,tmp_path,['mock'])
    run_phase(cfg,data,tmp_path,['mock'],'run',limit=2); assert len(calls)==8
    run_phase(cfg,data,tmp_path,['mock'],'run'); assert len(calls)==10
    run_phase(cfg,data,tmp_path,['mock'],'logprobs')
    l=Ledger(tmp_path); assert len(l.records('run'))==4 and len(l.records('logprobs'))==4
    with pytest.raises(ValueError): lock_config(dict(cfg,seed=2),tmp_path,data)
