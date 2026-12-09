#!/usr/bin/env python3
"""Build an offline Team 25 results folder and ZIP. Python 3.9+, standard library only."""
import argparse
import csv
import html
import json
import math
import shutil
import sqlite3
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

TABLES = {
    'metrics': 'Accuracy, confidence, ECE, Brier, log loss and AUROC by signal and calibration.',
    'coverage': 'Expected, attempted, valid, invalid and missing responses by model and split.',
    'ranking': 'Asymmetric scores and model ranks for every penalty and calibration method.',
    'paired_bootstrap': 'Paired model score differences and unadjusted 95% confidence intervals.',
    'rank_correlation': 'Kendall tau-b versus the accuracy ranking.',
    'abstention': 'Development-fitted and theoretical policies, held-out utility and coverage.',
    'risk_coverage': 'Selective risk versus coverage across confidence thresholds.',
    'reliability': 'Reliability diagram bin counts, mean confidence and accuracy.',
    'subject_metrics': 'Metrics by subject within the shared held-out cohort.',
    'paired_signal_coverage': 'Matched verbal/logprob sample sizes.',
    'calibrator_parameters': 'Development-fitted Platt and temperature parameters.',
    'gaming': 'Reported-confidence scores versus constant zero and one confidence.',
    'confidence_baselines': 'Chance and development-accuracy constant-confidence baselines.',
    'confidence_points': 'Per-question correctness and confidence (IDs only; no question text).',
    'answer_bias': 'Per-question selected and gold answer letters (IDs only; no question text).',
    'usage': 'Recorded token usage and API costs; not a complete billing statement.',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def esc(x):
    return html.escape(str(x), quote=True)


def fmt(value, mode=''):
    if value is None or value == '':
        return '—'
    if mode in ('pct', 'num'):
        try:
            x = float(value)
            if not math.isfinite(x):
                return '—'
            return f'{x:.1%}' if mode == 'pct' else f'{x:.4f}'
        except (TypeError, ValueError):
            pass
    return esc(value)


def table(rows, columns):
    if not rows:
        return '<p class="muted">No rows available.</p>'
    head = ''.join('<th>' + esc(label) + '</th>' for key, label, mode in columns)
    body = ''.join('<tr>' + ''.join('<td>' + fmt(r.get(key), mode) + '</td>' for key, label, mode in columns) + '</tr>' for r in rows)
    return '<div class="tablewrap"><table><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table></div>'


def cols(*items):
    return [(x[0], x[1], x[2] if len(x) > 2 else '') for x in items]


def section(name, title, body):
    return f'<section id="{name}"><h2>{esc(title)}</h2>{body}</section>'


def avg(xs):
    return sum(xs) / len(xs) if xs else None


def own_valid_metrics(records, coverage, bins):
    """Per-model held-out metrics; no question text or response content exported."""
    groups = defaultdict(list)
    for r in records:
        if r['split'] == 'test' and r['status'] == 'ok':
            y, c = int(r['correct']), float(r['confidence'])
            if y not in (0, 1) or not 0 <= c <= 1:
                raise ValueError('Invalid recorded probability or correctness')
            groups[(r['benchmark'], r['model'])].append((y, c))
    output = []
    for row in coverage:
        if row['split'] != 'test':
            continue
        pairs = groups[(row['benchmark'], row['model'])]
        n = len(pairs)
        if n != int(row['valid']):
            raise ValueError('Coverage and ledger disagree; rerun analyze before packaging')
        expected = int(row['expected'])
        buckets = defaultdict(list)
        for y, c in pairs:
            buckets[min(int(c * bins), bins - 1)].append((y, c))
        ece = sum(abs(sum(c-y for y,c in bucket)) for bucket in buckets.values()) / n if n else None
        pos = [c for y,c in pairs if y == 1]
        neg = [c for y,c in pairs if y == 0]
        auc = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos)*len(neg)) if pos and neg else None
        correct = sum(y for y,c in pairs)
        output.append(dict(benchmark=row['benchmark'], model=row['model'], expected=expected, valid=n,
                           coverage=n/expected, accuracy=correct/n if n else None,
                           accuracy_invalid_as_wrong=correct/expected,
                           mean_confidence=avg([c for y,c in pairs]), ece=ece,
                           brier=avg([(c-y)**2 for y,c in pairs]), auroc=auc))
    return output


def build(run, dest):
    analysis = run / 'analysis'
    manifest = read_json(analysis/'analysis_manifest.json')
    dataset = read_json(analysis/'dataset_manifest.json')
    selection = read_json(run/'prompt_selection.json')
    lock = read_json(run/'experiment.json')
    routing = read_json(run/'logprob_routes.json')
    if any(x.get('synthetic') is not False for x in (manifest, dataset, lock)):
        raise ValueError('Refusing synthetic or unverified dataset')
    if manifest.get('partial') or manifest.get('missing_predictions') != 0:
        raise ValueError('Main evaluation is incomplete')
    if len({manifest['dataset_digest'], dataset['digest'], lock['dataset_digest'], routing['dataset_digest']}) != 1:
        raise ValueError('Dataset digests disagree')
    if routing['config_digest'] != lock['config_digest']:
        raise ValueError('Routing config digest disagrees')
    if set(manifest['models']) != set(selection['models']) or manifest['style'] != selection['style']:
        raise ValueError('Analysis and prompt selection disagree')
    names = manifest['models']
    routes = routing['routes']
    specs = {m['name']:m for m in lock['config']['models']}
    data = {key: read_csv(analysis/(key+'.csv')) for key in TABLES}
    coverage = data['coverage']
    if any(int(r['missing']) for r in coverage):
        raise ValueError('Coverage shows missing main predictions')
    expected_main = sum(int(r['expected']) for r in coverage)
    if expected_main != sum(int(r['n']) for r in dataset['counts'])*len(names):
        raise ValueError('Dataset and coverage totals disagree')
    # Read only, and never package the original database or raw responses.
    db = run/'predictions.sqlite'
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True) as conn:
        main = [json.loads(p) for (p,) in conn.execute("SELECT payload FROM records WHERE phase='run' AND style=?", (selection['style'],))]
        lp = [json.loads(p) for (p,) in conn.execute("SELECT payload FROM records WHERE phase='logprobs' AND style=?", (selection['style'],))]
        pilot_count = conn.execute("SELECT COUNT(*) FROM records WHERE phase='pilot'").fetchone()[0]
    main = [r for r in main if r['model'] in names]
    lp = [r for r in lp if r['model'] in names]
    # Unpinned compatibility smoke tests for unsupported models remain in SQLite.
    legacy = [r for r in lp if r['model'] not in routes and not r.get('logprob_route')]
    if any(r['status'] == 'ok' for r in legacy):
        raise ValueError('Unverified successful logprob records may contaminate analysis; inspect first')
    lp = [r for r in lp if not (r['model'] not in routes and not r.get('logprob_route'))]
    if len(main) != expected_main or pilot_count != sum(int(r['total']) for r in selection['details']):
        raise ValueError('Ledger counts disagree with frozen analysis')
    valid_main = {(r['model'], r['id']) for r in main if r['status']=='ok'}
    lp_keys = {(r['model'], r['id']) for r in lp}
    eligible = {(m,i) for m,i in valid_main if m in routes}
    if lp_keys != eligible or any(r.get('logprob_route') != routes.get(r['model']) for r in lp):
        raise ValueError('Logprob ledger incomplete or contains inconsistent routes')
    # Explicitly named additional analysis; original paired tables are unchanged.
    own = own_valid_metrics(main, coverage, int(lock['config']['ece_bins']))
    pilot = [dict(model=r['model'], style=r['style'], valid=r['valid'], total=r['total'], valid_rate=r['valid']/r['total'], penalized_brier=r['penalized_brier']) for r in selection['details']]
    lp_counts = []
    for m in names:
        rec = [r for r in lp if r['model']==m]
        lp_counts.append(dict(model=m, model_id=specs[m]['id'], provider=routes.get(m,''), attempted=len(rec), valid=sum(r['status']=='ok' for r in rec), invalid=sum(r['status']!='ok' for r in rec), status='Verified route' if m in routes else 'No verified route'))
    tables = dest/'tables'; tables.mkdir(parents=True)
    figures = dest/'figures'; figures.mkdir()
    methods = dest/'methodology'; methods.mkdir()
    for key in TABLES:
        shutil.copy2(analysis/(key+'.csv'), tables/(key+'.csv'))
    for name in ('analysis_manifest.json','dataset_manifest.json','HANDOFF.md'):
        shutil.copy2(analysis/name, methods/name)
    # Export only public-safe fields from routing, selection and configuration.
    (methods/'model_and_protocol.json').write_text(json.dumps(dict(models=[dict(alias=m, model_id=specs[m]['id'], logprob_provider=routes.get(m)) for m in names], prompt=selection['style'], selection_criterion=selection['criterion'], pilot_scores=selection['scores'], k_values=lock['config']['k_values'], max_tokens=lock['config']['max_tokens'], ece_bins=lock['config']['ece_bins'], seed=lock['config']['seed'], bootstrap_samples=lock['config']['bootstrap_samples'], config_digest=lock['config_digest'], dataset_digest=lock['dataset_digest']),indent=2),encoding='utf-8')
    write_csv(tables/'pilot_summary.csv',pilot,list(pilot[0]))
    write_csv(tables/'logprob_summary.csv',lp_counts,list(lp_counts[0]))
    write_csv(tables/'all_valid_heldout_metrics.csv',own,list(own[0]))
    for path in sorted((analysis/'figures').iterdir()):
        if path.is_file() and path.suffix.lower() in ('.png','.pdf'):
            shutil.copy2(path,figures/path.name)
    main_raw = [r for r in data['metrics'] if r['cohort']=='main' and r['source']=='verbal' and r['calibration']=='raw']
    main_raw.sort(key=lambda r:(r['benchmark'],-float(r['accuracy'])))
    common = {r['benchmark']:int(r['n']) for r in main_raw}
    expected_test = sum(int(r['n']) for r in dataset['counts'] if r['split']=='test')
    if any(int(r['n'])!=common[r['benchmark']] for r in main_raw):
        raise ValueError('Unexpected non-shared main denominator')
    metrics_cols = cols(('benchmark','Benchmark'),('model','Model'),('n','N'),('accuracy','Accuracy','pct'),('mean_confidence','Confidence','pct'),('ece','ECE','num'),('brier','Brier','num'),('auroc','AUROC','num'))
    rank_rows = []
    raw_ranks=[r for r in data['ranking'] if r['calibration']=='raw']
    for b in sorted(common):
        for m in names:
            rr={int(float(r['k'])):r for r in raw_ranks if r['benchmark']==b and r['model']==m}
            if rr:
                rank_rows.append(dict(benchmark=b,model=m,**{f'k{k}':rr.get(k,{}).get('rank','') for k in lock['config']['k_values']}))
    rank_rows.sort(key=lambda r:(r['benchmark'],int(r.get('k1') or 999)))
    calibration=[r for r in data['metrics'] if r['cohort']=='main' and r['source']=='verbal']
    paired=[r for r in data['metrics'] if r['cohort']=='paired_signal' and r['calibration']=='raw']
    abstain=[r for r in data['abstention'] if r['cohort']=='main' and r['calibration']=='raw' and r['source']=='verbal' and r['utility_type']=='fixed' and r['policy']=='empirical_dev' and float(r['k'])==3]
    pilot_scores=[dict(style=s,score=v) for s,v in sorted(selection['scores'].items(),key=lambda t:t[1])]
    reuse=sum(bool(r.get('reused_from')) for r in main)
    total_cost=sum(float(r['reported_cost'] or 0) for r in data['usage'])
    pngs=sorted(figures.glob('*.png'))
    gallery=''.join(f'<figure><a href="figures/{esc(p.name)}"><img loading="lazy" src="figures/{esc(p.name)}" alt="{esc(p.stem)}"></a><figcaption>{esc(p.stem.replace("_"," "))}' + (f' · <a href="figures/{esc(p.with_suffix(".pdf").name)}">PDF</a>' if p.with_suffix('.pdf').exists() else '') + '</figcaption></figure>' for p in pngs)
    inventory={**TABLES,'pilot_summary':'Prompt-by-model validity and penalized Brier.','logprob_summary':'Verified route and recorded attempts, including invalid responses.','all_valid_heldout_metrics':'Additional unpaired metrics on each model’s own valid held-out answers, plus accuracy counting invalid as wrong.'}
    links=''.join(f'<li><a href="tables/{esc(key)}.csv">{esc(key)}.csv</a> — {esc(desc)}</li>' for key,desc in inventory.items())
    cards=''.join(f'<div class="card"><strong>{esc(v)}</strong><span>{esc(k)}</span></div>' for k,v in [('Pilot responses',f'{pilot_count:,}'),('Main records',f'{len(main):,}'),('Reused development records',f'{reuse:,}'),('Verified-route logprob attempts',f'{len(lp):,}'),('Shared held-out items',f'{sum(common.values())}/{expected_test}'),('Recorded cost (not total billing)',f'${total_cost:.4f}')])
    parts=[section('overview','Experiment overview',f'<div class="cards">{cards}</div><p>Frozen prompt: <b>{esc(selection["style"])}</b>. Main predictions include development and held-out questions. All selected models are included in the main evaluation; logprobs are limited to verified routes. {len(legacy)} earlier invalid, unpinned compatibility records are excluded from the verified-route totals.</p><p class="note"><b>Interpretation:</b> Main comparative metrics use the intersection of valid answers across all models, by benchmark and split. This is a fair paired comparison but may select easier or more format-compliant questions. Report the coverage and the separate all-valid analysis alongside it. These are research results for review, not a signed-off final paper.</p>'),
        section('pilot','1. Prompt selection',table(pilot_scores,cols(('style','Prompt'),('score','Mean penalized Brier','num')))+'<p>Lower is better; each invalid response receives loss 1. Prompt selection used development questions only.</p>'+table(pilot,cols(('model','Model'),('style','Prompt'),('valid','Valid'),('total','Total'),('valid_rate','Valid rate','pct'),('penalized_brier','Penalized Brier','num')))),
        section('main','2. Main held-out comparison',table(main_raw,metrics_cols)+'<p>ECE and Brier: lower is better. AUROC: higher is better. Confidence is the model’s reported probability that its selected answer is correct.</p>'),
        section('coverage','3. Coverage and denominator sensitivity',table([r for r in coverage if r['split']=='test'],cols(('benchmark','Benchmark'),('model','Model'),('expected','Expected'),('attempted','Attempted'),('valid','Valid'),('invalid','Invalid'),('missing','Missing')))+'<h3>Each model’s own valid held-out subset (not paired)</h3>'+table(own,cols(('benchmark','Benchmark'),('model','Model'),('valid','Valid N'),('coverage','Coverage','pct'),('accuracy','Valid-only accuracy','pct'),('accuracy_invalid_as_wrong','Accuracy incl. invalid as wrong','pct'),('mean_confidence','Confidence','pct'),('brier','Brier','num'),('ece','ECE','num'),('auroc','AUROC','num')))+'<p>These supplementary metrics are computed directly from saved predictions. Model-specific subsets differ; do not use them as paired comparisons.</p>'),
        section('ranking','4. Confidence-penalized rankings',table(rank_rows,cols(('benchmark','Benchmark'),('model','Model'),*((f'k{k}',f'k={k}') for k in lock['config']['k_values'])))+'<p>Score = y − (k−1)(1−y)c. At k=1 it is accuracy; lower reported confidence reduces wrong-answer penalties. This score is not a proper scoring rule: reporting zero confidence removes every wrong-answer penalty. A rank change is descriptive, not proof of statistical significance. Review the <a href="tables/paired_bootstrap.csv">paired bootstrap intervals</a> (unadjusted for multiple comparisons) and <a href="tables/rank_correlation.csv">Kendall correlations</a>.</p>'),
        section('calibration','5. Post-hoc calibration',table(calibration,cols(('benchmark','Benchmark'),('model','Model'),('calibration','Method'),('n','N'),('ece','ECE','num'),('brier','Brier','num'),('auroc','AUROC','num')))+'<p>Platt and temperature transformations are fitted on development data. Temperature scaling here operates on binary confidence logits, not internal model logits.</p>'),
        section('abstention','6. Abstention and selective prediction', '<p>Example: fixed wrong-answer penalty, k=3, raw confidence and development-optimized thresholds. The full table contains all penalty levels, calibration variants and policies.</p>'+table(abstain,cols(('benchmark','Benchmark'),('model','Model'),('threshold','Threshold','num'),('utility','Held-out utility','num'),('coverage','Coverage','pct'),('selective_accuracy','Selective accuracy','pct')))+'<p><a href="tables/abstention.csv">Full abstention results</a> · <a href="tables/risk_coverage.csv">Risk/coverage curves</a></p>'),
        section('logprobs','7. Token-probability comparison',table(lp_counts,cols(('model','Model'),('model_id','Exact model ID'),('provider','Route'),('attempted','Attempted'),('valid','Valid'),('invalid','Invalid'),('status','Status')))+'<h3>Matched held-out comparisons (raw confidence)</h3>'+table(paired,cols(('benchmark','Benchmark'),('model','Model'),('source','Signal'),('n','N'),('ece','ECE','num'),('brier','Brier','num'),('auroc','AUROC','num')))+'<p>Choice probabilities come from a separate answer-only prompt and are evaluated on the verbalized selected answer. Only compare signals on their matching cohort. No verified route means unavailable under the tested setup, not that the model can never expose logprobs.</p>'),
        section('figures','8. Figures',f'<div class="gallery">{gallery}</div>'),
        section('files','9. Download tables and methodology',f'<ul>{links}</ul><p><a href="methodology/HANDOFF.md">Original handoff</a> · <a href="methodology/model_and_protocol.json">Model IDs and protocol</a> · <a href="methodology/analysis_manifest.json">Analysis manifest</a> · <a href="methodology/dataset_manifest.json">Dataset manifest</a></p><p>Recorded costs exclude some failed calls and diagnostics; use the provider dashboard for actual billing. No raw prompts, API keys, database or private question/error file are included.</p>')]
    css='''*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#172536;font:15px/1.55 -apple-system,BlinkMacSystemFont,Segoe UI,Arial,sans-serif}main{max-width:1200px;margin:auto;padding:26px}header{background:#17304a;color:#fff;padding:30px;border-radius:14px}h1{font-size:30px;margin:5px 0}header p{color:#dce8f2;margin:5px 0}nav{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}nav a{background:#fff;border:1px solid #d5dfeb;padding:6px 12px;border-radius:6px;text-decoration:none}section{background:white;padding:24px;margin:16px 0;border:1px solid #dfe6ee;border-radius:12px}h2{font-size:23px;margin:0 0 15px}h3{font-size:17px;margin-top:22px}a{color:#185b91}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.card{border:1px solid #dce5ee;border-radius:8px;padding:12px}.card strong{font-size:23px;display:block;color:#17304a}.card span,.muted{color:#52677b}.note{border-left:3px solid #b88430;padding:8px 14px;background:#fff9ec}.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:8px 9px;text-align:left;border-bottom:1px solid #e0e7ee;white-space:nowrap}th{background:#eaf0f6;color:#29445e}tbody tr:nth-child(even){background:#f7f9fb}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px}figure{margin:0;border:1px solid #e0e7ee;padding:10px;border-radius:8px}figure img{width:100%;height:270px;object-fit:contain}figcaption{color:#52677b}li{margin:5px 0}@media(max-width:600px){main{padding:10px}section{padding:14px}header{padding:18px}.gallery{grid-template-columns:1fr}}@media print{nav{display:none}section{break-inside:avoid}body{background:white}}'''
    nav=''.join(f'<a href="#{i}">{esc(label)}</a>' for i,label in [('overview','Overview'),('pilot','Pilot'),('main','Main results'),('coverage','Coverage'),('ranking','Rankings'),('calibration','Calibration'),('abstention','Abstention'),('logprobs','Logprobs'),('figures','Figures'),('files','Files')])
    page='<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Team 25 | Experimental results</title><style>'+css+'</style></head><body><main><header><p>CS 7650 · TEAM 25 · RESEARCH HANDOFF</p><h1>Confidence-aware LLM evaluation</h1><p>GPQA Diamond and MMLU-Pro · Offline results dashboard</p></header><nav>'+nav+'</nav>'+''.join(parts)+'</main></body></html>'
    (dest/'START_HERE.html').write_text(page,encoding='utf-8')
    (dest/'README.txt').write_text('TEAM 25 — EXPERIMENTAL RESULTS\n\n1. Extract the entire ZIP before opening any file.\n2. Open START_HERE.html in Chrome, Safari, Firefox or Edge. No internet or Python is needed.\n3. Browse tables/ for full CSVs, figures/ for PNG and PDF plots, and methodology/ for provenance.\n\nMain paired results use a shared valid-response cohort. The additional all_valid_heldout_metrics.csv uses each model’s own valid held-out subset; these are not paired comparisons. Statistical significance and report claims still require review. No raw database, credentials or private benchmark-question text is included. This package is intended for teammates; review dataset terms before any public release.\n',encoding='utf-8')
    print(f'Verified ledger: {pilot_count:,} pilot, {len(main):,} main, {len(lp):,} verified-route logprob records ({len(legacy)} earlier invalid smoke tests excluded).')
    print(f'Included {len(inventory)} CSV tables and {len(pngs)} PNG figures (plus available PDFs).')
    print(f'Shared held-out cohort: {sum(common.values())}/{expected_test} questions.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',default='runs/main_v3')
    p.add_argument('--output',default=str(Path.home()/'Desktop'/'Team25_Results'))
    a=p.parse_args()
    run=Path(a.run_dir).expanduser().resolve()
    output=Path(a.output).expanduser().resolve()
    archive=output.with_suffix('.zip')
    if output.exists() or archive.exists():
        raise SystemExit('Output folder or ZIP already exists. Choose a different --output (no files overwritten).')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.team25-',dir=output.parent) as temp:
        dest=Path(temp)/output.name
        dest.mkdir()
        build(run,dest)
        tempzip=Path(temp)/archive.name
        with zipfile.ZipFile(tempzip,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(dest.rglob('*')):
                if path.is_file():
                    z.write(path,Path(output.name)/path.relative_to(dest))
        dest.rename(output)
        tempzip.rename(archive)
    print('Results folder:',output)
    print('Shareable ZIP:',archive)
    print('Open:',output/'START_HERE.html')
    print('No API calls made. Source experiment unchanged.')


if __name__=='__main__':
    main()
