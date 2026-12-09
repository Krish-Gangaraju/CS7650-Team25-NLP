"""Generate tables and plots from frozen predictions, not manually entered results."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import read_json, write_json
from .runner import Ledger, lock_config
from .metrics import metric_summary, reliability, score, fit_calibrator, choose_threshold, policy, theoretical_threshold, paired_ci


def analyze(cfg,dataset,folder,names,allow_partial=False):
    lock_config(cfg,folder,dataset)
    folder=Path(folder)
    out=folder/'analysis'; out.mkdir(exist_ok=True)
    figures=out/'figures'; figures.mkdir(exist_ok=True)
    selection=read_json(folder/'prompt_selection.json')
    if sorted(names)!=selection['models']: raise ValueError('Analyze the frozen model set.')
    ledger=Ledger(folder)
    rows=dataset['rows']; index={r['id']:r for r in rows}
    style=selection['style']; ks=cfg['k_values']; bins=cfg['ece_bins']
    if 1 not in ks: raise ValueError('k_values must include 1')
    raw={phase:{(r['model'],r['id']):r for r in ledger.records(phase) if r['style']==style and r['model'] in names} for phase in ('run','logprobs')}
    coverage=[]; summaries=[]; rankings=[]; pairwise=[]; correlations=[]; policies=[]; curves=[]; rel=[]; errors=[]; bias=[]; subjects=[]; paired=[]; params=[]; points=[]; gaming=[]; baselines=[]; usage=[]
    missing=0
    for b in sorted({r['benchmark'] for r in rows}):
        for split in ('dev','test'):
            ids=sorted(r['id'] for r in rows if r['benchmark']==b and r['split']==split)
            for m in names:
                vals=[raw['run'].get((m,i)) for i in ids]
                n=sum(v is not None for v in vals); valid=sum(v is not None and v['status']=='ok' for v in vals)
                missing+=len(ids)-n
                lp=[raw['logprobs'].get((m,i)) for i in ids]
                coverage.append(dict(benchmark=b,split=split,model=m,expected=len(ids),attempted=n,valid=valid,invalid=n-valid,missing=len(ids)-n,logprob_valid=sum(v is not None and v['status']=='ok' for v in lp)))
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    if missing and not allow_partial: raise ValueError(f'{missing} missing main predictions; see coverage.csv, resume run. --allow-partial is exploratory only.')
    for b in sorted({r['benchmark'] for r in rows}):
        common={}
        for split in ('dev','test'):
            common[split]=sorted(r['id'] for r in rows if r['benchmark']==b and r['split']==split and all(raw['run'].get((m,r['id']),{}).get('status')=='ok' for m in names))
            if not common[split]: raise ValueError(f'No common valid {b}/{split} rows')
        def get(m,phase,ids):
            rec=[raw[phase][m,i] for i in ids]
            return np.array([r['correct'] for r in rec]),np.array([r['confidence'] for r in rec])
        main={}; calibrated_main={}
        for m in names:
            yd,cd=get(m,'run',common['dev']); yt,ct=get(m,'run',common['test']); main[m]=(yt,ct)
            chance=np.array([1/len(index[i]['options']) for i in common['test']])
            for label,cc in [('random_choice_confidence',chance),('dev_accuracy_constant',np.full(len(yt),yd.mean()))]:
                baselines.append(dict(benchmark=b,model=m,baseline=label,**metric_summary(yt,cc,bins)))
            for i,y,c in zip(common['test'],yt,ct):
                points.append(dict(benchmark=b,model=m,id=i,correct=int(y),confidence=float(c)))
            for i in common['test']:
                r=raw['run'][m,i]; q=index[i]
                bias.append(dict(benchmark=b,model=m,id=i,predicted=chr(65+r['answer']),gold=chr(65+q['gold']),options=len(q['options'])))
            for subject in sorted({index[i]['subject'] for i in common['test']}):
                mask=np.array([index[i]['subject']==subject for i in common['test']]); subjects.append(dict(benchmark=b,model=m,subject=subject,**metric_summary(yt[mask],ct[mask],bins)))
            wrong=sorted(((i,c) for i,y,c in zip(common['test'],yt,ct) if not y),key=lambda v:(-v[1],v[0]))[:10]
            for i,c in wrong:
                r=raw['run'][m,i]; q=index[i]; errors.append(dict(benchmark=b,model=m,id=i,subject=q['subject'],confidence=float(c),predicted=chr(65+r['answer']),gold=chr(65+q['gold']),question=q['question'],selected_answer=q['options'][r['answer']],correct_answer=q['options'][q['gold']]))
            def analyze_signal(source,dev_y,dev_c,test_y,test_c,cohort):
                variants={'raw':(dev_c,test_c)}
                for method in ('platt','temperature'):
                    fn, info=fit_calibrator(dev_y,dev_c,method)
                    if fn is not None:
                        variants[method]=(fn(dev_c),fn(test_c)); params.append(dict(benchmark=b,model=m,source=source,cohort=cohort,method=method,**info))
                for method,(dc,tc) in variants.items():
                    tag=dict(benchmark=b,model=m,source=source,cohort=cohort,calibration=method)
                    summaries.append(dict(**tag,**metric_summary(test_y,tc,bins)))
                    rel.extend(dict(**tag,**v) for v in reliability(test_y,tc,bins))
                    for k in ks:
                        for kind in ('asymmetric','fixed'):
                            threshold=choose_threshold(dev_y,dc,k,kind)
                            for label,t in [('answer_all',0.),('abstain_all',np.nextafter(1.,2.)),('empirical_dev',threshold),('theoretical',theoretical_threshold(k,kind))]:
                                policies.append(dict(**tag,k=k,utility_type=kind,policy=label,**policy(test_y,tc,k,kind,t)))
                        if cohort=='main' and source=='verbal':
                            rankings.append(dict(**tag,k=k,score=float(score(test_y,tc,k).mean())))
                    for t in np.r_[np.linspace(0,1,101),np.nextafter(1.,2.)]:
                        curves.append(dict(**tag,**policy(test_y,tc,3,'asymmetric',t)))
                return variants
            variants=analyze_signal('verbal',yd,cd,yt,ct,'main')
            for method,(_,tc) in variants.items(): calibrated_main.setdefault(method,{})[m]=(yt,tc)
            for k in ks:
                gaming.append(dict(benchmark=b,model=m,k=k,reported=float(score(yt,ct,k).mean()),always_zero=float(score(yt,np.zeros_like(ct),k).mean()),always_one=float(score(yt,np.ones_like(ct),k).mean()),accuracy=float(yt.mean())))
            # Compare the same selected answers on exactly the same subset for each signal.
            lp={s:[i for i in common[s] if raw['logprobs'].get((m,i),{}).get('status')=='ok'] for s in ('dev','test')}
            if lp['dev'] and lp['test']:
                for phase in ('run','logprobs'):
                    dy,dc=get(m,phase,lp['dev']); ty,tc=get(m,phase,lp['test'])
                    source='verbal' if phase=='run' else 'choice_logprob'
                    analyze_signal(source,dy,dc,ty,tc,'paired_signal')
                paired.append(dict(benchmark=b,model=m,dev_n=len(lp['dev']),test_n=len(lp['test']),main_dev_n=len(common['dev']),main_test_n=len(common['test'])))
        for method,models in calibrated_main.items():
            if set(models)!=set(names): continue
            for k in ks:
                baseline=[models[m][0].mean() for m in names]
                values=[score(*models[m],k).mean() for m in names]
                tau=kendalltau(baseline,values).statistic
                correlations.append(dict(benchmark=b,calibration=method,k=k,kendall_tau_b=float(tau) if np.isfinite(tau) else None,n_models=len(names)))
                for a,bm in itertools.combinations(names,2):
                    diff,lo,hi=paired_ci(score(*models[a],k),score(*models[bm],k),cfg['bootstrap_samples'],cfg['seed'])
                    pairwise.append(dict(benchmark=b,calibration=method,k=k,model_a=a,model_b=bm,n=len(common['test']),difference=diff,ci_low=lo,ci_high=hi))
    tables={'metrics':summaries,'ranking':rankings,'paired_bootstrap':pairwise,'rank_correlation':correlations,'abstention':policies,'risk_coverage':curves,'reliability':rel,'confident_errors_PRIVATE':errors,'answer_bias':bias,'subject_metrics':subjects,'paired_signal_coverage':paired,'calibrator_parameters':params,'confidence_points':points,'gaming':gaming,'confidence_baselines':baselines}
    frames={key:pd.DataFrame(val) for key,val in tables.items()}
    ranks=frames['ranking']; ranks['rank']=ranks.groupby(['benchmark','calibration','k'])['score'].rank(ascending=False,method='min').astype(int)
    for key,frame in frames.items(): frame.to_csv(out/(key+'.csv'),index=False)
    make_plots(frames,figures,names,dataset['synthetic'])
    status={'synthetic':dataset['synthetic'],'partial':bool(missing),'dataset_digest':dataset['digest'],'models':names,'style':style,'main_cohort':'intersection of valid parsed answers on same questions for all models, by benchmark and split','missing_predictions':missing,'n_bootstrap':cfg['bootstrap_samples'],'notes':['Confidence-choice probabilities use a separate answer-only prompt, evaluated on the verbalized selected answer.','CIs are unadjusted paired percentile intervals over questions, not model sampling uncertainty.','Temperature scaling operates on binary confidence logits, not model token logits.','Do not claim results for excluded invalid rows. Inspect coverage.csv.','The confidence-aware score is not a proper scoring rule; see gaming.csv.']}
    write_json(out/'analysis_manifest.json',status)
    write_json(out/'dataset_manifest.json',{'synthetic':dataset['synthetic'],'sources':dataset.get('sources'),'revisions':dataset.get('revisions'),'seed':dataset.get('seed'),'digest':dataset['digest'],'counts':[{ 'benchmark':b,'split':s,'n':sum(r['benchmark']==b and r['split']==s for r in rows)} for b in sorted({r['benchmark'] for r in rows}) for s in ('dev','test')]})
    for phase in ('pilot','run','logprobs'):
        for m in names:
            rec=[r for r in ledger.records(phase) if r['model']==m]
            u=[(r.get('metadata') or {}).get('usage') or {} for r in rec]
            usage.append(dict(phase=phase,model=m,records=len(rec),records_with_usage=sum(bool(v) for v in u),prompt_tokens=sum(v.get('prompt_tokens') or 0 for v in u),completion_tokens=sum(v.get('completion_tokens') or 0 for v in u),reported_cost=sum(float(v.get('cost') or 0) for v in u),records_with_cost=sum(v.get('cost') is not None for v in u)))
    pd.DataFrame(usage).to_csv(out/'usage.csv',index=False)
    # Machine-derived handoff with no invented conclusions.
    met=frames['metrics']; base=met[(met.cohort=='main')&(met.calibration=='raw')]
    lines=['# '+('SYNTHETIC SOFTWARE TEST — NOT RESEARCH EVIDENCE' if dataset['synthetic'] else 'Experimental handoff'),'',f'Frozen prompt: {style}. Models: {", ".join(names)}.',f'Missing main predictions: {missing}. See coverage.csv for invalid responses and denominators.','', '## Main held-out results','', '```csv',base[['benchmark','model','n','accuracy','mean_confidence','ece','brier','auroc']].to_csv(index=False).strip(),'```','','## Raw asymmetric ranking by k','','```csv',ranks[ranks.calibration=='raw'][['benchmark','model','k','score','rank']].to_csv(index=False).strip(),'```','','## Interpretation checklist','- Check whether rankings change (not just gaps).','- Compare paired confidence intervals; overlapping zero is inconclusive.','- Compare paired verbal/logprob metrics only on matching cohorts.','- Check held-out utility and coverage for dev-fitted abstention thresholds.','- Inspect gaming.csv: setting confidence to zero avoids all wrong-answer penalties.','- Do not use this file as a substitute for interpreting actual experiments.']
    (out/'HANDOFF.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Generated tables, figures and HANDOFF.md in {out}')


def make_plots(frames,folder,names,synthetic):
    def save(fig,stem):
        if synthetic: fig.suptitle('SYNTHETIC SOFTWARE TEST — NOT RESEARCH RESULTS',fontsize=10,color='crimson')
        fig.tight_layout(); fig.savefig(folder/(stem+'.png'),dpi=180); fig.savefig(folder/(stem+'.pdf')); plt.close(fig)
    ranks=frames['ranking']; met=frames['metrics']; rel=frames['reliability']; curves=frames['risk_coverage']; pts=frames['confidence_points']
    for b in ranks.benchmark.unique():
        raw=ranks[(ranks.benchmark==b)&(ranks.calibration=='raw')]
        for metric,yl in [('score','Asymmetric score'),('rank','Rank (1 = best)')]:
            fig,ax=plt.subplots(figsize=(7,4))
            for m,g in raw.groupby('model'):
                g=g.sort_values('k'); ax.plot(g.k,g[metric],marker='o',label=m)
            if metric=='rank': ax.invert_yaxis(); ax.set_yticks(range(1,len(names)+1))
            ax.set(xlabel='Penalty k',ylabel=yl,title=b.upper()); ax.legend(fontsize=8); ax.grid(alpha=.2); save(fig,f'{b}_{metric}')
        fig,ax=plt.subplots(figsize=(5,5)); ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
        sub=rel[(rel.benchmark==b)&(rel.cohort=='main')&(rel.calibration=='raw')]
        for m,g in sub.groupby('model'): ax.plot(g.confidence,g.accuracy,marker='o',label=m)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean confidence',ylabel='Observed accuracy',title=b.upper()); ax.legend(fontsize=8); save(fig,f'{b}_reliability')
        fig,ax=plt.subplots(figsize=(7,4)); sub=curves[(curves.benchmark==b)&(curves.cohort=='main')&(curves.calibration=='raw')]
        for m,g in sub.groupby('model'):
            g=g.dropna(subset=['selective_risk']).sort_values('coverage'); ax.plot(g.coverage,g.selective_risk,label=m)
        ax.set(xlabel='Coverage',ylabel='Selective error rate',title=b.upper(),xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); save(fig,f'{b}_risk_coverage')
        fig,axes=plt.subplots(len(names),1,figsize=(7,max(3,len(names)*2)),sharex=True,squeeze=False)
        for ax,m in zip(axes[:,0],names):
            p=pts[(pts.benchmark==b)&(pts.model==m)]
            for y,label in [(0,'Incorrect'),(1,'Correct')]:
                v=p[p.correct==y].confidence; ax.hist(v,bins=np.linspace(0,1,11),alpha=.55,label=label)
            ax.set_ylabel(m); ax.legend(fontsize=7)
        axes[-1,0].set_xlabel('Verbal confidence'); save(fig,f'{b}_confidence_histogram')
        fig,ax=plt.subplots(figsize=(7,4)); p=met[(met.benchmark==b)&(met.cohort=='main')]; pivot=p.pivot(index='model',columns='calibration',values='brier'); pivot.plot.bar(ax=ax); ax.set(ylabel='Brier score',title=b.upper()); ax.tick_params(axis='x',rotation=20); save(fig,f'{b}_calibration_brier')
