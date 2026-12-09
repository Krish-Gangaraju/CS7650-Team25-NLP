# Team 25 — Confidence-targeted benchmark re-scoring

A from-scratch, reproducible implementation of the CS 7650 proposal. **No previous reported numbers are included.** No LLM training is required. The only fitted parameters are small confidence calibrators and abstention thresholds. Real results are not included in this distribution; run the workflow below to collect them.

## 1. Setup (Mac/Linux)

Open the unzipped folder in VS Code, then open Terminal → New Terminal. Python 3.11 or 3.12 recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python -m pytest -q
python main.py demo
```

Windows PowerShell: use `py -3.11 -m venv .venv`, `.venv\Scripts\Activate.ps1`, `Copy-Item .env.example .env`. The demo intentionally uses fake questions and fake predictions ONLY for software testing; outputs are watermarked and isolated under `runs/SYNTHETIC_TEST_ONLY`. Never use them as research evidence. The regular CLI refuses synthetic datasets.

## 2. Get data and compute access

- Request/accept the [GPQA dataset terms](https://huggingface.co/datasets/Idavidrein/gpqa) while logged in. Create a read token at https://huggingface.co/settings/tokens and put it in `.env` as `HF_TOKEN=...`. GPQA's gate explicitly prohibits exposing its examples online. Do not publish questions, answers, raw responses, or qualitative examples that reveal them. If using hosted APIs, check the provider's data handling/retention and the dataset terms; use permitted no-training/private inference endpoints or run locally if necessary. The second dataset is [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro).
- Fastest route: a hosted inference API. Create an API key at https://openrouter.ai/keys, set a spending limit in the provider dashboard, and add `OPENROUTER_API_KEY=...` to `.env`. API billing is separate from ChatGPT. Never share/commit keys.
- `python main.py list-models` checks current model IDs and pricing. The included config offers Qwen2.5-7B, Qwen2.5-72B, Llama 3.1 8B and GPT-4o-mini through OpenRouter; actual availability/price/limits can vary. Verify them first. If necessary replace IDs in config.json **before starting**. Use `extra` for provider-specific settings, e.g. provider routing/privacy options. Document model substitutions and exact served models/providers. Temperature 0 is requested, not a guarantee of deterministic hosted inference. API outputs can change across providers and dates.
- Optional local inference: `pip install -r requirements-local.txt`. The config also contains Qwen2.5 1.5B and 7B and Llama 3.2 3B (Llama may require access). Auto device selects CUDA, Apple MPS, then CPU. Local 1.5B is the smallest starting point. 7B FP16 weights alone use approximately 14 GB (plus overhead). CUDA-only 4-bit option: install bitsandbytes separately and set `quantize_4bit: true` on the model in config before starting. Do not assume a particular Mac has enough memory. Colab/Georgia Tech GPU resources are alternatives; preserve the experiment folder between sessions. You do not need CUDA if all models use hosted inference.

## 3. Freeze config and prepare benchmark

Default sampling follows the revised proposal: GPQA Diamond 198 (50 dev, 148 evaluation); MMLU-Pro 400 across subjects (100 dev, 300 evaluation). GPQA answer choices are deterministically shuffled. MMLU-Pro retains source option order. Both use deterministic proportional subject sampling/splitting. Dataset revisions and a checksum are recorded. Edit config.json before running; it is frozen at first pilot call.

```bash
python main.py prepare
```

If you receive a 401/403, confirm the Hugging Face dataset access approval and token. Do not substitute unofficial leaked copies. If another error occurs, read the traceback and verify the environment and dataset schema. The loader expects the official schemas. `prepare` refuses to overwrite an existing dataset; use `--run-dir runs/experiment2` (before subcommand) for a different experiment. Use the same run directory in all commands.

## 4. Pilot prompts, then run actual experiments

The following is a fast API-only four-model plan. The model subset is a deliberate reduction from the original eight-model plan; discuss the change with your mentor. The default models are two open-weight families, one larger open-weight model, and a closed model. If desired, include the local `qwen-1.5b` in place of a hosted model to obtain full choice-token probabilities. Use the identical chosen model set at pilot selection and analysis.

```bash
# Small real connectivity smoke test: 2 questions × 3 prompts × 4 models.
python main.py pilot --models qwen-api llama-api gpt-api qwen72-api --limit 2 --workers 2
# Resume to complete the dev-only pilot (3 styles × 100 items per model).
python main.py pilot --models qwen-api llama-api gpt-api qwen72-api --workers 4
python main.py select-prompt --models qwen-api llama-api gpt-api qwen72-api
# Run all 598 questions (dev + test); successful records are checkpointed.
python main.py run --models qwen-api llama-api gpt-api qwen72-api --workers 4
python main.py analyze --models qwen-api llama-api gpt-api qwen72-api
```

The pilot chooses one common prompt by mean dev Brier score, assigning maximum loss to malformed responses. Test data are never used for prompt selection or calibration. You can run different models in separate calls, but don't run multiple processes writing to the same experiment at once. Re-run the same command after a crash; SQLite skips already recorded predictions. `--retry-invalid` retries malformed outputs (document this if used and do not selectively retry by correctness). Never edit prediction records manually. The code stops on persistent provider errors and stores completed calls. Increase/decrease `--workers` based on rate limits (default 4; max 32). Local inference stays sequential. `--limit` only limits the first N rows; don't use it for final analysis. `--allow-partial` is for exploratory analysis only.

**Logprob extension:** The local backend computes complete normalized next-token label probabilities for the answer-only prompt. It uses the probability of the SAME answer selected by the verbal-confidence run, not the argmax of a new prediction. API support varies: for API models, set `logprobs: true` before the pilot ONLY if the provider supports top_logprobs. The code rejects truncated distributions that omit any answer label; missing logprobs are not filled in. A separate answer-only prompt is used, so this is a paired confidence-signal comparison, not the exact token probability under the original JSON prompt. API and local token conventions may differ. For robust comparisons, prefer local inference. Example hybrid plan (requires local dependencies):

```bash
# Use a new run directory throughout if you already started the API-only plan.
python main.py --run-dir runs/hybrid prepare
python main.py --run-dir runs/hybrid pilot --models qwen-1.5b qwen-api llama-api gpt-api
python main.py --run-dir runs/hybrid select-prompt --models qwen-1.5b qwen-api llama-api gpt-api
python main.py --run-dir runs/hybrid run --models qwen-1.5b qwen-api llama-api gpt-api
python main.py --run-dir runs/hybrid logprobs --models qwen-1.5b
python main.py --run-dir runs/hybrid analyze --models qwen-1.5b qwen-api llama-api gpt-api
```

To compare two open models using logprobs, use `qwen-7b` as an additional local model, subject to compute. Only models selected in the pilot may be used for the run. For a fresh run with other models, pick a different directory. Keep a record of changes; don't select model sets after looking at test rankings.

### Compute budget

Four models × (300 pilot + 598 main) = 3,592 calls before logprob requests or retries. Logprob extraction adds up to 598 forward passes/calls per model. A pilot of 10 per benchmark instead of 50 reduces calls by 960 across four models; change `pilot_per_benchmark` before starting and document this deviation. Actual token cost depends on question length, provider and output. Estimate input and output token charges from the smoke test/provider dashboard and current model prices; `usage.csv` reports recorded usage (reported cost only when returned). No price or runtime guarantee. Use the provider's budget cap. The analysis is CPU-only.

## 5. What the implementation measures

- Main comparisons use the intersection of valid parsed outputs from all models, separately by benchmark and split. `coverage.csv` reports exclusions/missing attempts; this complete-case choice can bias results and must be disclosed. If invalid responses are substantial, inspect the failure modes and rerun with a predeclared protocol. Do not compare models on mismatched sets. Per-benchmark, held-out metrics use at most 148/300 items; dev data are not part of final scores.
- Accuracy, mean confidence, equal-width 10-bin ECE, binary Brier, binary log loss (clipped), AUROC of correctness, confidence for correct/wrong predictions. `confidence_baselines.csv` compares constant dev-accuracy and uniform-choice confidence on the same predictions; this is not a random-answer classifier.
- Original asymmetric utility: `s_k = y - (k-1)*(1-y)*c`, k=1,2,3,5,10. The k=1 sanity check is ordinary accuracy. The function rewards reporting zero confidence on every question, even for wrong answers. It is not a proper scoring rule. Treat it as a cost-sensitive ranking experiment, not an intrinsically valid measure of true calibration. The gaming table demonstrates this explicitly. Brier and log loss are proper scoring baselines for correctness confidence.
- Rankings, Kendall tau-b with ties, paired 5,000-resample question bootstrap differences (unadjusted 95% percentile CIs). Claims about significance must account for multiple comparisons and sample limitations. Rank gaps can grow mechanically with k without indicating better calibration. A lack of rank reversals is a valid finding.
- Platt scaling on logit(confidence) and binary temperature scaling on the same quantity; both fitted exclusively on dev data. This is not multiclass model-logit temperature scaling. Calibrators are fit per model/benchmark/signal. A single-class dev set cannot fit a calibrator; it is skipped.
- Abstention: answer-all, abstain-all, dev-optimized thresholds and theoretical thresholds, with held-out utility, coverage, and selective accuracy. Both original asymmetric utility and a conventional fixed penalty (+1 correct, -(k-1) wrong, 0 skipped) are tested, as the progress report proposed the latter too. For calibrated c, asymmetric threshold is 0 for k≤2, (k-2)/(k-1) otherwise; fixed penalty threshold is (k-1)/k. Empirical threshold uses max dev mean utility, ties broken toward higher coverage. All utility denominators include skipped items. Test threshold sweep is descriptive only; never tune on test results.
- Separate paired verbal/logprob comparisons on matching IDs. Confidence histograms, reliability, risk-coverage, rank/score plots, subject and predicted-letter diagnostics, and local high-confidence error review. Qualitative categorization is a human task, not automatically invented. No semantic entropy extension (originally optional).

## 6. Outputs and report handoff

`runs/main/analysis/` (or your chosen run directory) contains:

| Output | Purpose |
|---|---|
| `HANDOFF.md` | Automatically generated numbers and interpretation prompts, not a written report |
| `metrics.csv` | Held-out accuracy/calibration, paired signal and raw/Platt/temperature variants |
| `ranking.csv`, `rank_correlation.csv` | Confidence-aware ranking and rank correlation |
| `paired_bootstrap.csv` | Pairwise score gaps and confidence intervals |
| `abstention.csv`, `risk_coverage.csv` | Fixed and asymmetric abstention utilities, coverage and risk curves |
| `reliability.csv`, `confidence_points.csv` | Calibration and confidence diagnostics |
| `gaming.csv`, `confidence_baselines.csv` | Scoring vulnerability and simple confidence baselines |
| `subject_metrics.csv`, `answer_bias.csv` | Subject-level and answer-letter analysis |
| `paired_signal_coverage.csv`, `calibrator_parameters.csv` | Logprob coverage and fit parameters |
| `coverage.csv`, `usage.csv` | Completeness and reported token/cost usage |
| `analysis_manifest.json`, `dataset_manifest.json` | Reproducibility metadata |
| `confident_errors_PRIVATE.csv` | Private review of incorrect high-confidence answers; never publish GPQA items |
| `figures/` | PDF and PNG score/rank, calibration, risk-coverage, histogram and Brier plots |

The original predictions and metadata are in `predictions.sqlite`; dataset and frozen config/prompt files are in the run directory. Keep them private as evidence. Check all results (especially coverage, model metadata, possible parsing failures, statistical uncertainty), then select figures and tables for the report. Use `pip freeze > environment-lock.txt` after the successful real run to record your actual package versions. Do not invent experimental results or reuse unverified previous results. If earlier submitted results were fabricated, correct the record with course staff.

## 7. Public Git repository

The updated final report instructions require a public Git repo link. The code is ready for local Git initialization after testing. `.gitignore` excludes all runs, datasets, `.env` and SQLite logs. Keep a private copy of the full experiment output. If publishing results, manually copy only permitted aggregate tables/figures and safe manifests into `published_results/`, inspect files first, and do not expose GPQA examples, raw outputs, credentials, or restricted content. Don't publish synthetic outputs. The final report should describe the actual experiments and clearly acknowledge AI coding assistance/external sources as required by the course.

```bash
git init
git add .
git status --short  # inspect before committing
git commit -m "Implement confidence-aware evaluation pipeline"
```

Create an empty public repo on GitHub, then follow GitHub's instructions to add the remote and push. Do not push `.env` or raw data. Put the repo URL in the final ACL report or Canvas submission comments.

## Source references

- GPQA: https://arxiv.org/abs/2311.12022 and https://huggingface.co/datasets/Idavidrein/gpqa
- MMLU-Pro: https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro and https://arxiv.org/abs/2406.01574
- Calibration: Guo et al. (2017), https://proceedings.mlr.press/v70/guo17a.html; Platt (1999), probabilistic outputs for support vector machines.
- Hugging Face chat templates: https://huggingface.co/docs/transformers/main/chat_templating
- OpenRouter API: https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request
- Team 25 proposal, revised methodology and official CS 7650 final report guidelines supplied by the team. Follow the course's academic-integrity policy and verify any citations in your paper.

## Verification status

Offline tests exercise dataset normalization/splits, parsing, scoring, calibration, thresholds, paired bootstrap, logprob normalization, and mocked inference/resume. The explicit synthetic integration run exercises analysis and plot generation. **No actual benchmark download or model inference was performed in the build environment** (no network, GPU or authorized API key). Provider compatibility, dependencies on a clean local environment, and actual benchmark results must be verified by you. The test/demo is not a substitute for actual experiments.
