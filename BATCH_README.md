# Optional batch transport

This script supports the existing GPT-4o-mini, GPT-4o and Claude Haiku 5.5 model IDs for `pilot` and `run`. It does not change config.json, prompt templates, max_tokens, or scoring. The request format uses the base model slug and the dedicated OpenRouter batches endpoint. Batch and sync routing can select different providers: disclose the transport/provider in the report. Batch records include those fields. No live API test was possible here.

Before submission, verify that GPQA/MMLU-Pro terms and the provider data-use and retention policies permit this processing. OpenRouter's batch docs describe retaining requests/results for up to 30 days. Do not include restricted data or run state in public Git. Use `--benchmark mmlu` to limit the initial test to MMLU-Pro if its terms allow that processing. `--confirm-data-use` is required for all submissions.

Run from the existing project folder with the virtual environment active. Stop any sync runner evaluating the same model and phase; never run both transports for overlapping items. Different models can run concurrently, though local SQLite write contention and API budget limits are possible; collect after stopping sync if needed.

```sh
python batch_runner.py --phase pilot --model gpt4o-api plan
python batch_runner.py --phase pilot --model gpt4o-api --benchmark mmlu --limit 2 --confirm-data-use submit
python batch_runner.py --phase pilot --model gpt4o-api collect
```

Repeat collect until a terminal status and import count are displayed. Collect is a status GET, not a new inference call. Then submit remaining questions by removing the limit and benchmark filter only if both datasets' terms permit it. Repeat for Claude. To use it for main experiments, change `--phase pilot` to `--phase run` after prompt selection is frozen. Existing ledger records (including invalid responses) are skipped, in keeping with default main.py behavior. Failed transport requests remain missing; do not select a prompt until all eight pilots are complete.

One outstanding job per model/phase is allowed. State is saved under runs/main_v3/batch_jobs before submission. If a POST is ambiguous (network failure or 5xx), do not delete the manifest or blindly resubmit. Identify the correct batch on OpenRouter, verify its model, time, and number of requests, and attach its ID with `python batch_runner.py --phase pilot --model gpt4o-api recover --batch-id YOUR_VERIFIED_BATCH_ID`. If no batch was accepted, only then archive the uncertain manifest and resubmit. A clear HTTP rejection can be retried after resolving its cause. No automatic paid resubmission. If batches aren't supported for your account, use main.py for missing items only after verifying no outstanding job exists.

API docs: https://openrouter.ai/docs/batch-quickstart
