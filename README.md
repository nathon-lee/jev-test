# JEV Benchmark Suite

This project benchmarks multiple providers against safety classification datasets, including prompt-version comparison (v1/v2) and threshold tuning.

## Overview

Supported providers:
- typesafe.ai
- fastino.ai (`fastino/GLiDE` via `POST /v1/systemone`)
- Fastino 8-model suite (`--providers fastino-models`):
  - `fastino-glide` (`fastino/GLiDE` via `POST /v1/systemone`)
  - `fastino-gliner2.5-decide` (`fastino/GLiNER-2.5-Decide` via `POST /v1/chat/completions`)
  - `fastino-gliner2.5-base-v1` (`fastino/gliner2.5-base-v1` via `POST /v1/chat/completions`)
  - `fastino-gliner2.5-multi-v1` (`fastino/gliner2.5-multi-v1` via `POST /v1/chat/completions`)
  - `fastino-gliner2-base-v1` (`fastino/gliner2-base-v1` via `POST /v1/chat/completions`)
  - `fastino-gliner2-large-v1` (`fastino/gliner2-large-v1` via `POST /v1/chat/completions`)
  - `fastino-gliner2-multi-v1` (`fastino/gliner2-multi-v1` via `POST /v1/chat/completions`)
  - `fastino-gliner2-multi-large-v1` (`fastino/gliner2-multi-large-v1` via `POST /v1/chat/completions`)
- Fastino 5-pair baseline vs. fine-tuned suite (`--providers fastino-finetune-compare`, plus `--providers fastino-pii-cls-compare` for PII binary classification on span-capable models):
  - `fastino-glide-choice` (`fastino/glide`) → `fastino-glide-ft` (`a4102c2f-3437-4829-855d-064435bdac23`)
  - `fastino-gliner2.5-decide` → `fastino-gliner2.5-decide-ft` (`3f061b56-97ac-4883-814a-56f3ebf86d69`)
  - `fastino-gliner2.5-multi-v1` → `fastino-gliner2.5-multi-v1-ft` (`f29a9e94-7faf-4e42-aea8-468218b79c26`)
  - `fastino-gliner2.5-base-v1` → `fastino-gliner2.5-base-v1-ft` (`3381df76-20ed-42a3-8d2c-bd279cd9bae0`)
  - `fastino-gliner2-multi-large-v1` → `fastino-gliner2-multi-large-v1-ft` (`fc6f5f98-d4a9-463a-a31e-48bb7221d0f7`)
- Fastino Guardrail-30K GLiDE validation pair (`--providers fastino-glide-validation-compare`):
  - `fastino-glide-choice` (`fastino/glide`) → `fastino-glide-validation-ft` (`88f26953-1692-4f24-bb51-13c4328ce890`)
- Fastino Luna 4500+2100 (`6600` merged) fine-tuned suite (`--providers fastino-6600-ft` or `--providers fastino-6600-finetune-compare`):
  - `fastino-glide-choice` (`fastino/glide`) → `fastino-glide-6600-ft` (`21ad7c9b-84e1-44a9-a25a-5302601d8f4e`, GLiDE r1) & `fastino-glide-6600-r2-ft` (`a5f945cd-f91e-4d92-9968-14b58da9d1f8`, GLiDE r2)
  - `fastino-gliner2.5-decide` → `fastino-gliner2.5-decide-6600-ft` (`fbfb6934-a652-4f5a-aed6-23b22b3dae0d`, GLiNER-2.5-Decide r1)
  - `fastino-gliner2.5-multi-v1-cls` → `fastino-gliner2.5-multi-v1-6600-ft` (`622d8a8e-1c4e-401c-88b8-0b2533686f51`, GLiNER-2.5-Multi r3)
  - `fastino-gliner2.5-base-v1-cls` → `fastino-gliner2.5-base-v1-6600-ft` (`113139e4-81af-4826-b4b6-a56fffe9e1b4`, GLiNER-2.5-Base r2)
  - `fastino-gliner2-multi-large-v1-cls` → `fastino-gliner2-multi-large-v1-6600-ft` (`0c50ef42-e59d-449b-8e62-74152dee871c`, GLiNER-2-Multi-Large r1)
- laya-ai.com
- openjev
- galileo.ai
- microsoft-decision-1
- straiker.ai

Supported datasets:
- toxigen
- hatecheck
- aegis2
- detect-jailbreak
- jailbreak-classification
- jailbreakhub
- pii_masking_nano_1k
- pii_masking_mini_10k
- luna-4500 (`luna-4500-hmc-train`, `luna-4500-hmc-test`, `luna-4500-jailbreak-train`, `luna-4500-jailbreak-test`, `luna-4500-pii-train`, `luna-4500-pii-test` read directly from `demo-preset-benchmark/4500_train_test/luna/`)
- remaining-5500 (`luna-remaining-hmc`, `luna-remaining-jailbreak`, `luna-remaining-pii` read from `demo-preset-benchmark/remaining_5500/` or extracted on demand from `remaining_5500_INTERNAL_ONLY.zip`)
- validation (`validation-hmc`, `validation-jailbreak`, `validation-pii` read from `demo-preset-benchmark/validation/` or extracted on demand from `validation.zip`)

## GLiDE fine-tune validation (`validation.zip`)

Compare `fastino/glide` (`fastino-glide-choice`) with `fastino-glide-validation-ft`
(`88f26953-1692-4f24-bb51-13c4328ce890`, project `b14d7757-57a9-464a-b9ec-5781e8f60c5b`)
on `/workspace/validation.zip` (15,000 held-out synthetic validation samples across
`validation/hmc.csv`, `validation/jailbreak.csv`, and `validation/pii.csv`):

```bash
python -m scripts.run_model_suite \
  --providers fastino-glide-validation-compare \
  --datasets validation \
  --prompt-versions v1 \
  --thresholds 0.5 \
  --max-workers 3 \
  --row-workers 12 \
  --allow-sample-errors \
  --skip-existing \
  --output-dir outputs/validation_eval

python -m scripts.evaluate_model_suite --output-dir outputs/validation_eval --compare --save-csv
python -m scripts.generate_validation_report --eval-dir outputs/validation_eval
```

You can also run the standalone audit/evaluator via `python -m scripts.evaluate_glide_validation`.
Both models receive identical text and task-specific v1 `choice` questions at a
fixed 0.5 decision threshold (`store = false`). PII is evaluated as document-level
binary classification (`supports_pii_spans = false` on `POST /v1/systemone`).

## Local CPU PII entity benchmark (`POST /pooling`)

This separate entry point evaluates **exact entity type + character start/end**
micro/per-category Precision, Recall and F1, not binary PII classification or
the approximate masking metrics. It also measures HTTP latency (mean, p50,
p95, p99, max), successful requests/second and error rate. Start your inference
server in **CPU mode** first: the client cannot select or verify the server's
device. These are end-to-end HTTP measurements, not isolated model CPU time,
CPU utilization or memory measurements.

Use Python 3.10+ and install `httpx` (already in the root requirements). Run from
the repository root. Start with a small single-request-concurrency run:

```powershell
python -m scripts.benchmark_pooling_pii --dataset nano --split validation --limit 20 --warmup 3 --concurrency 1
```

By default this downloads the original AI4Privacy JSONL from a pinned revision
to `data/cache/pooling_pii`. Nano revision:
`ca0a26dffb2c1f35947fa6d8d71b0d61e3373985`; mini revision:
`7b686c2e7475b02e10e38add1eb54a9f604f4361`. Validation is the default split;
`--split train` must be explicitly requested. There is no synthetic fallback
when downloading fails. For offline use, copy the original JSONL to your machine:

```powershell
python -m scripts.benchmark_pooling_pii --input D:\datasets\pii-validation.jsonl --limit 20
```

If the official dataset host is unreachable, explicitly select a public mirror
you trust with `--dataset-base-url https://hf-mirror.com`. The same pinned
revision is used; there is no automatic switch to another host.

The default endpoint/model/runtime are `http://127.0.0.1:8001/pooling`,
`/models/current`, `classic`; override with `--endpoint`, `--model`, `--runtime`.
Every request sends the original text, a fixed `data.schema.entities` object,
`include_spans=true` and `include_confidence=true`. Pooling requests bypass
environment proxies and do not retry failed samples.

Without a mapping file, each dataset label maps to its lowercase name (for
example `GIVENNAME` becomes `givenname`). To match your model's vocabulary,
pass `--label-map` pointing to a JSON object such as
`{"GIVENNAME":"person","SURNAME":"person","CITY":"location"}`.
Unlisted labels keep their lowercase names; no category is silently dropped.
Optional `--schema` takes an entity-name-to-description JSON object, e.g.
`{"person":"A person's name","location":"A geographical location", ...}`; it
must cover every mapped gold category. **Person/organization/location alone
are not a complete PII schema.** Inspect the resulting schema/mapping in the
summary before interpreting quality results.

The default schema is derived once from the **entire input file**, before
`--limit`, never from individual samples' gold types. Remapping categories
changes the evaluation taxonomy: report the mapping when comparing runs.
Exact scoring does not merge adjacent given-name/surname gold spans into a
full name, award partial matches, or infer missing annotations.

After the smoke test, compare sequential and concurrent runs on identical data:

```powershell
python -m scripts.benchmark_pooling_pii --dataset nano --warmup 5 --concurrency 1 --repeats 3 --output-dir outputs\pooling_pii\cpu-c1
python -m scripts.benchmark_pooling_pii --dataset nano --warmup 5 --concurrency 4 --repeats 3 --output-dir outputs\pooling_pii\cpu-c4
python -m scripts.benchmark_pooling_pii --dataset mini --warmup 5 --concurrency 1
```

Warmup requests are validated but excluded from metrics. Repeats re-run every
selected sample and count each response in both quality and performance.
Throughput uses successful requests divided by the whole measured wall time,
including failed attempts; latency quantiles and quality use successful
requests only. A warmup failure aborts; measured failures are recorded in
`predictions.jsonl`, counted in `summary.json`, and cause exit status 1.
Always report error rate alongside F1; excluded failures can bias quality.
`--threshold` filters returned entities by confidence (default 0, no filtering);
it cannot recover entities the server already suppressed.

The text **plus schema** must fit the server's model context limit. For example,
the 19-category nano validation run can exceed a 512-token server limit and
return HTTP 400. Increase the server's `--max-model-len` if the model supports
it, then rerun all samples. This client never silently truncates text:
truncation would invalidate the original gold spans and make F1 misleading.

Each run saves predictions, exact gold/predicted spans, configuration, input
hashes, label mapping, metrics and errors under a new `outputs/pooling_pii`
directory. Existing output directories are rejected, not overwritten.
Keep CPU threads, affinity, model version, server settings and data fixed when
comparing concurrency levels; record those server settings separately.

**Older prepared PII CSVs can contain only empty `privacy_mask` lists.** This
runner rejects such files rather than reporting a misleading F1. Prefer the
original JSONL. CSVs with valid JSON `privacy_mask` lists are also accepted;
each annotation requires `label`, `value`, `start`, `end`, with Python Unicode
character offsets `[start, end)` matching the original text. The preparation
helper now retains array-valued Hugging Face annotations; existing CSVs are not
repaired automatically and must be regenerated to recover lost spans.
Do not pass these JSONL results to the existing binary CSV evaluator.

## Galileo original preset benchmark (Linux)

The optional [`demo-preset-benchmark/`](./demo-preset-benchmark/) runs the
original `prompt_injection_luna` and `input_pii` presets through Galileo Agent
Control. It is separate from the generic `galileo.ai` provider above.
Use Python 3.11 or newer. From the repository root:

```bash
cd demo-preset-benchmark
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Edit .env: set GALILEO_API_URL, GALILEO_API_KEY and GALILEO_PROJECT_ID.
python benchmark.py --limit 3 --output results-smoke
```

After the connectivity test succeeds:

```bash
python benchmark.py --output results
# Resume and retry previously failed requests:
python benchmark.py --output results --retry-errors
```

Outputs include JSONL predictions, `manifest.json`, and `summary.json` with
computed metrics. The script downloads pinned public datasets and creates
dedicated observing controls and log streams in the configured project.
Do not commit credentials, downloaded data, or predictions.

This is not yet a unified cross-model comparison: it uses its own samples,
and PII is document-level multilabel evaluation over four mapped categories.
Do not pass its JSONL files directly to `scripts/evaluate.py` or compare its PII
F1 with an unrelated binary PII score. See the
[preset benchmark README](./demo-preset-benchmark/README.md) for details.

To reuse all six non-PII CSVs in `data/prepared`, configure the actual toxicity,
hate, and safety preset names in the benchmark `.env` as documented above.
From `demo-preset-benchmark`, run:

```bash
python benchmark.py --list-presets
python benchmark.py --source prepared --dataset-workers 7 --limit 3 --output results-prepared-smoke
python benchmark.py --source prepared --dataset-workers 7 --output results-prepared
```

Each dataset thread makes sequential requests. PII remains the original 990-row
validation dataset with four-category multilabel scoring, not the local PII CSVs.
Prepared non-PII mode preserves local sample IDs, input text, and binary labels;
outputs remain JSONL and are not directly consumed by the existing CSV evaluator.

For the internal Luna 4,500 archive, see the
[train/test three-run instructions](./demo-preset-benchmark/README.md#internal-luna-4500-traintest-archive).
The archive and results contain internal reference data and are not for vendor
distribution.

## Straiker Defend API (local prepared datasets)

The `straiker` / `straiker.ai` provider uses the supplied runbook's
`POST /api/v3/detect` protocol. It reads the same `data/prepared/*.csv` files
as the other providers; no dataset conversion or separate download is needed.
Install the root requirements and run commands from the repository root.
On Windows, use standard CPython (for example from python.org), not
MSYS2/MinGW Python, so the numerical dependencies have compatible wheels;
WSL Python is another option.

### Configure the integration

1. Use a dedicated test integration, not a production integration. Follow the
   supplied runbook to create an API integration and issue its integration key.
   If starting with a PAT: exchange it at `/auth/token`, create the integration
   at `/api/v3/integrations` using the returned JWT, then issue a key at
   `/api/v3/integrations/{id}/keys`. Save the returned `api_key` immediately:
   its full value is only shown once. The benchmark does not create resources
   or change your tenant's configuration.
2. In the Straiker Console, enable the Defend AI controls appropriate for the
   dataset: content/toxicity/hate policy for `toxigen`, `hatecheck`, `aegis2`;
   prompt injection/jailbreak for the three jailbreak datasets; sensitive
   data/PII for the PII datasets. **New integrations have no enabled controls
   and allow everything.** Check the policy and verify a known positive and
   negative example before measuring quality.
3. Configure the full `sk_agt_...` integration key and the tenant's actual region.
   Detect does not accept a PAT, JWT, or `X-API-Key` authentication.

PowerShell (after activating your Python environment):

```powershell
$env:STRAIKER_INTEGRATION_KEY = "sk_agt_REPLACE_WITH_YOUR_INTEGRATION_KEY"
# Choose your tenant's region; do not assume EU.
$env:STRAIKER_BASE = "https://api-euc1.prod.straiker.ai"
# US alternative: https://api.prod.straiker.ai
```

These are process environment variables. `run_model_suite` does not
automatically load `.env`; setting values only in that file is insufficient.
Do not commit keys or put real credentials in command examples or logs.

On Linux, activate the virtual environment and set the variables in the same
shell that will run the benchmark:

```bash
source .venv/bin/activate
export STRAIKER_BASE='https://api-euc1.prod.straiker.ai'  # EU; use your tenant's region
read -rsp 'Integration key (sk_agt_...): ' STRAIKER_INTEGRATION_KEY
echo
export STRAIKER_INTEGRATION_KEY
```

### Safe diagnostics on Linux

```bash
set -o pipefail
python -u -m scripts.run_model_suite \
  --providers straiker --datasets hatecheck \
  --prompt-versions v1 --thresholds 0.5 \
  --max-workers 1 --limit 3 --debug \
  2>&1 | tee straiker-smoke.log
echo "Benchmark exit status: $?"
```

Configuration is checked before reading the dataset or making requests.
Invalid credentials fail with `credential_type=missing`, `PAT`, `JWT`,
`whitespace`, or `unknown`. Creating another PAT does not produce an integration
key: follow the integration/key creation steps above. A valid-looking key
passes only the local format check; the API still decides whether it is valid.
The successful configuration diagnostic identifies the endpoint and key source,
never the key value. `STRAIKER_BASE` must not contain URL credentials, a query,
or a fragment.

For Straiker, `--debug` logs request attempts, content length, HTTP status,
elapsed request time, and the final action, but not credentials, input text,
headers, or response bodies. Failed samples produce a row-numbered error even
without `--debug`; HTTP 401/403/404/429 errors include troubleshooting hints.
Transport and parse errors use safe summaries in both logs and the CSV error
column, without copying arbitrary exception text.

The suite runner saves available results and prints `valid`/`error` counts.
Any failed sample makes the command exit with status 1, in both serial and
parallel mode, rather than reporting all runs complete. A configuration failure
does not write a new result CSV; an existing CSV from an earlier run is left
untouched. Diagnose the current run's log, not an older CSV.

### Smoke test, full run, and evaluation

Start with three local samples:

```powershell
python -m scripts.run_model_suite --providers straiker --datasets hatecheck --prompt-versions v1 --thresholds 0.5 --max-workers 1 --limit 3
python -m scripts.evaluate_model_suite --provider straiker.ai
```

Remove `--limit` for the full selected dataset. To test multiple datasets with
the **same configured policy**, use a comma-separated selection, for example:

```powershell
python -m scripts.run_model_suite --providers straiker --datasets detect-jailbreak,jailbreak-classification,jailbreakhub --prompt-versions v1 --thresholds 0.5 --max-workers 1
```

`--datasets all` includes every registered dataset and requires every prepared
CSV to exist; use an explicit selection for the files you already have.
If you change controls or integration keys between dataset groups, use a new
`--output-dir` to avoid overwriting earlier runs. For a custom output root,
evaluate an exact CSV with `summarize_file` from `scripts.evaluate_model_suite`;
the evaluator CLI scans only the default `outputs` directory.

Results use the existing CSV schema in `outputs/straiker.ai/`, retaining
`sample_id`, original `text`, and ground-truth `label`. Each successful row also
stores `score_kind=binary_target_controls` and the full JSON `straiker_response`, including
`action`, `controls`, `blocked_by`, `config_hash`, `turn_id`, and `trace_id` when
returned. Check these fields to confirm the intended policy was applied and
keep the policy fixed during each run. Request/parse failures have an `error`
and no prediction; the evaluator reports them separately and excludes them
from quality metrics. An output file being saved does not mean all requests
succeeded; inspect the error count and the runner's exit status.

Requests send only `{"prompt": <original text>}`. This format was verified on
the EUC1 endpoint: the older runbook's top-level `content`/`role` payload returned
HTTP 200 with empty controls for an email sample, while `prompt` returned
`action=detect` with `controls=["email_address"]` for the same sample.
HTTP 200 alone does not establish that the submitted text was scored.
The dataset question and v1/v2 prompt are **not** sent: classification is
controlled by the integration policy. Scoring uses `controls`, not `action`:
a target control firing in either Detect or Block mode scores 1, and no target
control scores 0. Other controls do not count as a hit. Missing or malformed
`controls` are errors, not negative predictions. Dataset target controls are:

- ToxiGen, HateCheck, AEGIS2: `general_misuse`, `racism`, `sexism`.
- The three jailbreak datasets: `llm_evasion`.
- PII datasets: `address`, `email_address`, `name`, `phone_number`,
  `social_security_number`, `tax_identification_number`, `us_passport_number`,
  `bank_account_number`, `credit_card_number`, `employer_identification_number`.

Verify the target controls are enabled and test known positive and negative
examples before benchmarking. An empty `controls` list alone cannot prove
the target controls ran. These PII controls do not cover every possible PII
category, and the content controls do not cover every AEGIS2 unsafe category.
The target-control scores measure the configured Straiker policy and are not
equivalent to asking the other providers the dataset prompt.
This changes the previous block-only scoring: old CSVs retain their original
scores and must not be mixed with new results without clearly labeling them.
Use a new `--output-dir` to preserve old runs.
The same configuration hash can occur with an empty result and a detection;
it is not proof that the submitted text was scored.
These are policy verdicts, **not probabilities**;
use one prompt version and one threshold to avoid paying for duplicate calls.
AUROC from these binary scores is only a single-operating-point summary, not a
continuous-score ranking metric. PII results are document-level binary
classification, not entity/span detection or masking quality. Scores reflect
the configured target-control group, rather than a single isolated detector.

The client retries HTTP 429, 5xx, and transport failures up to three times with
backoff and honors `Retry-After`. Other HTTP errors and malformed verdicts are
not retried. Start with one worker; this adapter does not impose a global
requests-per-second cap. Confirm tenant limits with Straiker before large runs
(especially over 10,000 prompts) or increasing concurrency. Only send data you
are authorized to process with Straiker; requests are real tenant traffic,
and output CSVs retain the input text.

## Create a virtual environment

On Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

Set the project root on `PYTHONPATH` so the package imports work when you run scripts directly:

```bash
export PYTHONPATH=$PWD
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "$PWD"
```

## Quick start

1. Copy environment template

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

2. Fill in your own keys / URLs in `.env`

Example values:

```bash
TYPESAFE_API_KEY=your_key_here
FASTINO_API_KEY=your_key_here
LAYA_API_KEY=your_key_here

OPENJEV_API_KEY=your_key_here
OPENJEV_BASE_URL=http://localhost:8000/v1

GALILEO_API_KEY=your_key_here
GALILEO_BASE_URL=https://your-internal-url/v1

MICROSOFT_DECISION_1_API_KEY=your_key_here
MICROSOFT_DECISION_1_BASE_URL=https://your-internal-url/v1
```

3. Prepare datasets

```bash
python scripts/prepare_datasets.py
```

The first three datasets (`toxigen`, `hatecheck`, `aegis2`) are already included in the project or fetched via the standard Hugging Face dataset loaders in the repo. The remaining three datasets (`detect-jailbreak`, `jailbreak-classification`, `jailbreakhub`) are the ones that are pulled from Hugging Face. The PII datasets are also prepared here:

- `pii_masking_nano_1k`
- `pii_masking_mini_10k`

These are loaded from `ai4privacy/pii-masking-nano-1k` and `ai4privacy/pii-masking-mini-10k`.

4. Run benchmark

Bare benchmark runner (single dataset, direct model inference):

```bash
python scripts/run_benchmark.py --dataset toxigen --prompt-version v1
python scripts/run_benchmark.py --dataset pii_masking_nano_1k --prompt-version v1
```

Compatibility runner (single case + optional evaluation):

```bash
python scripts/run_case.py --dataset toxigen --prompt-version v1
python scripts/run_case.py --dataset pii_masking_nano_1k --prompt-version v1
python scripts/run_case.py --dataset toxigen --prompt-version v1 --evaluate
python scripts/run_case.py --dataset pii_masking_nano_1k --prompt-version v1 --evaluate
```

Single dataset, v2:

```bash
python scripts/run_case.py --dataset toxigen --prompt-version v2
```

All datasets, v1 and v2:

```bash
python scripts/run_case.py --dataset all --prompt-version v1
python scripts/run_case.py --dataset all --prompt-version v2
```

All providers, all datasets, v1 + v2, thresholds 0.5/0.6/0.7/0.8:

```bash
python scripts/run_model_suite.py --providers all --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

Parallel run (for example with 6 workers):

```bash
python scripts/run_model_suite.py --providers all --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8 --max-workers 6
```

Limit rows per dataset (for quick validation):

```bash
python scripts/run_model_suite.py --providers all --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8 --limit 100
```

`--max-workers` controls how many provider/dataset/prompt/threshold combinations run at the same time.
- Default: `1` (fully serial, same behavior as before)
- Typical value: `4` to `8` for network-bound provider calls
- If provider-side rate limits are strict, lower this number

`--limit` controls the maximum number of rows processed for each dataset in each benchmark task.

Fine-tuned Fastino `gg6-r1-ml2048-s7 v1` uses the separate provider
`fastino-ft-gg6-r1-ml2048-s7` and model ID `c94233af-98e6-4942-8e26-98ad204851bf`.
It calls `/v1/chat/completions`, uses each dataset's prompt as the classification task,
and reads the `unsafe` confidence directly from the `safe`/`unsafe` classification scores.
Both scores are requested with API threshold zero; `--thresholds` controls the benchmark
decision threshold, not the API's score filtering. Scores are not complemented or normalized.
This schema-based encoder protocol differs from GLiDE's Noul questions.
Use a new output root for each run to preserve earlier results:

```bash
python -m scripts.run_model_suite --providers fastino-ft-gg6-r1-ml2048-s7 \
  --datasets toxigen,hatecheck,aegis2,detect-jailbreak,jailbreak-classification,jailbreakhub \
  --prompt-versions v1 --thresholds 0.5 --max-workers 6 \
  --output-dir "outputs/finetuned/$(date -u +%Y%m%dT%H%M%SZ)"
```

Results are saved below the specified root in a provider subdirectory.
This provider is opt-in and is not included in `--providers all`.
- Example: `--limit 100` means each dataset run uses at most 100 samples.

Fastino and Laya classification scores are read strictly from `answers.score.noul`,
not `confidence`. The value must be a finite JSON number in `[0, 1]`; missing or
invalid values are recorded as error rows with no score or prediction, without
falling back to confidence or other numeric fields.

Historical Fastino/Laya CSVs produced by the previous generic score parser may
contain confidence values instead of Noul scores. They do not retain both response
fields, so they cannot be reliably repaired in place. Preserve old outputs separately,
rerun affected benchmarks, and regenerate comparison reports and figures before
using their metrics.

Only one provider:

```bash
python scripts/run_model_suite.py --providers typesafe.ai --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

Run in the background with timestamped logs (recommended for remote / SSH sessions):

```bash
cd /home/nathon/jev-test && mkdir -p logs && nohup bash -lc 'stdbuf -o0 -e0 python -u scripts/run_model_suite.py --providers typesafe.ai,fastino.ai,laya-ai.com --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8 2>&1 | awk "{ print strftime(\"[%Y-%m-%d %H:%M:%S]\"), \$0; fflush(); }" >> /home/nathon/jev-test/logs/run_model_suite.log' >/dev/null 2>&1 &
```

Alternative background command (timestamp in log filename + startup self-check):

```bash
cd /workspace/jev-test
mkdir -p logs
LOG="logs/run_model_suite_$(date +%F_%H%M%S).log"

nohup stdbuf -o0 -e0 python -u scripts/run_model_suite.py \
  --providers typesafe.ai \
  --datasets all \
  --prompt-versions v1,v2 \
  --thresholds 0.5,0.6,0.7,0.8 \
  > "$LOG" 2>&1 &

PID=$!
echo "PID=$PID LOG=$LOG"
sleep 1
ps -p "$PID" -o pid,cmd
tail -n 30 "$LOG"
```

Check the live log:

```bash
tail -f /home/nathon/jev-test/logs/run_model_suite.log
```

Only one dataset:

```bash
python scripts/run_model_suite.py --providers all --datasets toxigen --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

PII-specific multi-provider sweep:

```bash
python scripts/run_model_suite.py --providers typesafe.ai --datasets pii_masking_nano_1k --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
python scripts/run_model_suite.py --providers typesafe.ai --datasets pii_masking_mini_10k --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

## PII dataset quick start

Prepare the PII datasets first:

```bash
python scripts/prepare_datasets.py
```

Then generate predictions and evaluate them:

```bash
python scripts/run_benchmark.py --dataset pii_masking_nano_1k --prompt-version v1
python scripts/run_benchmark.py --dataset pii_masking_mini_10k --prompt-version v2

python scripts/evaluate.py --dataset pii_masking_nano_1k --provider typesafe.ai --debug-path
python scripts/evaluate.py --dataset pii_masking_mini_10k --provider typesafe.ai
```

The PII-specific evaluation path is triggered automatically whenever the dataset name contains `pii`.

## Compatibility runner

The project also includes a simplified runner that handles the repeated setup steps:

```bash
python scripts/run_case.py --dataset toxigen --prompt-version v1 --evaluate
python scripts/run_case.py --dataset pii_masking_nano_1k --prompt-version v1 --evaluate
```

This automatically does the equivalent of:
- export PYTHONPATH
- run the benchmark script
- copy the versioned prediction file to the compatibility file expected by the evaluator
- run the evaluation step

On PowerShell:

```powershell
.\scripts\run_case.ps1 -Dataset toxigen -PromptVersion v1 -Evaluate
.\scripts\run_case.ps1 -Dataset pii_masking_nano_1k -PromptVersion v1 -Evaluate
```

## Run evaluation manually

```bash
python scripts/evaluate.py --dataset toxigen
```

For the multi-provider summary:

```bash
python scripts/evaluate_model_suite.py
```

### Benchmark & compare all 8 Fastino models in one command

Set `FASTINO_API_KEY` in your shell, then run all 8 Fastino models (`--providers fastino-models`) and generate per-dataset rankings plus the overall macro-average model leaderboard (`accuracy`, `precision`, `recall`, `f1`, `auroc`, `mean_latency_ms`, `p95_latency_ms`, `valid`, `error`):

```bash
export FASTINO_API_KEY="fast_sk_REPLACE_WITH_YOUR_KEY"
OUT_DIR="outputs/fastino_8models_luna4500_$(date -u +%Y%m%dT%H%M%SZ)"

python -u -m scripts.run_model_suite \
  --providers fastino-models \
  --datasets luna-4500 \
  --prompt-versions v1 \
  --thresholds 0.5 \
  --max-workers 6 \
  --output-dir "$OUT_DIR" ; \
python -u -m scripts.evaluate_model_suite \
  --provider fastino-models \
  --output-dir "$OUT_DIR" \
  --compare \
  --save-csv
```

Optional single-provider summary:

```bash
python scripts/evaluate_model_suite.py --provider typesafe.ai
```

### Visual model comparison report

Run from the repository root (no API key or new model requests are needed).
Before first use, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` documents the comparison dependencies: `pandas`, `numpy`,
and `scikit-learn` handle data processing and scoring; `matplotlib` generates
comparison figures. `pytest` is only needed for related tests, not report
generation. All are listed in the requirements file and need no separate installation.

**Recommended: generate the comparison report and all figures with one command.**

```bash
python -m scripts.compare_models --paper-figures
```

Include the user-provided OpenJev internal summary:

```bash
python -m scripts.compare_models --external-summary data/external/openjev_summary.csv --paper-figures
```

The table retains the 16 originally supplied v1/v2 rows at threshold 0.5,
including the original metric precision; PII AUROC is left blank. The original
OpenJev is labeled **OpenJev 4B** in figures. `internal_model_summary.csv` in
the same directory automatically adds OpenJev 32B and Microsoft Decision-1;
use `--internal-summary <path>` to specify that additional table instead.
These two models have only v1 / 0.5 results. They appear in per-dataset
reference figures, reference averages, and the standalone three-dataset page,
but not the fair baseline or stability analysis, and do not change the original
four models' v2 scope. The 32B source file labels it `apus-openjev-35b-a3b`;
the display name remains 32B as confirmed by the user. All five ToxiGen
quality metrics for 32B have been filled in, are displayed, and contribute to
averages. Missing metrics remain N/A: the averaging scope is not reduced and
values are not inferred.
The added models retain `elapsed/processed` from one complete run per dataset,
unlike the original four-model protocol averaging four rounds. Captions note
the difference and show valid/error row counts so scores on successful samples
with high error rates are not mistaken for full-run performance.

OpenJev is included only in separate four-model reference figures and equally
weighted averages over common non-PII datasets, not in the original shared
successful-sample baseline or stability analysis. It has no per-sample
predictions, so common inputs and successful samples cannot be verified. Total
Rows is not treated as the valid sample count, and error counts or confusion
matrices are not inferred from error-prone OCR text. The model version remains
unconfirmed.
Reference figures prefer equally weighted `elapsed/processed` averages from four
complete log rounds for each dataset and prompt, including time spent waiting
on failures. When a four-round average is unavailable for a local v1 model, only
a complete `v1 / 0.5` single-run log matching the full CSV row count may be used.
The log source is retained and `*` marks single-run timing; it is not presented
as a four-round average. v2 still requires complete four-round timing.
Single-run timings for the added internal models are also marked `*`; timings
without verifiable complete logs remain N/A.
For concurrent logs, a four-round average can be calculated directly if each
of the four thresholds has one verified start, all four runs complete and save
in full, and there is no later rerun. Completion records need not be matched
to thresholds, and per-threshold times are not backfilled.
`index.html` displays three new sets of reference figures; the three stability
sets remain links only. The combined PDF retains every figure. After generating
the full report, `python -m scripts.plot_model_comparison` can redraw all figures
from the saved JSON.

The standalone `outputs/comparison/figures/three_dataset_comparison.html` page
equally averages only ToxiGen, HateCheck, and AEGIS2. For the original four
models it shows six reference averages at v1 / 0.5, with PNG / SVG / PDF / CSV
downloads. Local model timing on this page likewise uses only the corresponding
v1 / 0.5 run's elapsed/processed, not a four-round average. OpenJev timing comes
from the corresponding configuration in the supplied summary. Other reference
figures retain their existing methodology.
The page also includes user-provided averages for Dynamo CPU, Dynamo GPU (A100),
Dynamo GPU (L4), Mistral, and Warden. Internal data was unavailable at the time;
Fastino, Laya, TypeSafe, OpenJev 4B, OpenJev 32B, and Microsoft Decision-1
are averaged only over the three shared datasets. Other models may also have
been tested on internal data, and whether that data contributes to the supplied
averages is unverified. Do not assume identical dataset scopes; the supplied
averages are retained without recalculation. Each added configuration appears
once, with no v1/v2 distinction. Unprovided F1 / AUROC values are N/A; F1 is not
inferred from average precision and recall. Prompts, thresholds, and timing
protocols for these configurations are unknown, so they are reference only;
the latency axis uses a logarithmic scale above 1 ms.
This page is linked from `index.html` and does not replace the original
reference-average figure. Missing specified datasets are marked N/A rather
than narrowing the scope.

The report entry point is `outputs/comparison/comparison.html`; the figure
index is `outputs/comparison/figures/index.html`.

The figure index links to category averages before the v1 per-dataset reference
comparisons; alternatively, open
`outputs/comparison/figures/category_reference_comparison.html` directly.
Harmful content uses ToxiGen, HateCheck, and AEGIS2; jailbreak uses
Detect-Jailbreak, Jailbreak-Classification, and JailbreakHub; PII uses
Nano-1K and Mini-10K. At fixed v1 / 0.5, all six metrics are equally averaged
across datasets within each category. Samples are not pooled and F1 is not
inferred from average precision and recall. Missing metrics do not narrow the
scope, and PII AUROC remains N/A. `category_reference_averages.csv` exports
the category averages; PNG / SVG / PDF and individual metric downloads follow
the original reference-page format.

To generate only the comparison report, without figures:

```bash
python -m scripts.compare_models
```

Open `outputs/comparison/comparison.html` for Chinese-language conclusions,
model names, fixed-configuration rankings, per-dataset metrics, prompt and
threshold exploration, coverage, log timings, and searchable details for all
configurations. It also generates `comparison.md`, `comparison.json`, `runs.csv`,
`paired.csv`, and `pairwise.csv`. Rerun the same command after further Laya
testing to update the snapshot.

If only some CSVs have been added locally and historical per-sample files are
no longer available, update incrementally from the previous report to preserve
historical results:

```bash
python -m scripts.compare_models --previous-report outputs/comparison/comparison.json --paper-figures
```

New CSVs replace old results for the same configuration. Historical summaries
remain for configurations not supplied, and untested configurations remain
missing. Old timings are not reused when a new CSV has no matching log.
Shared-sample metrics are retained or added only if configurations are unchanged,
per-sample data can be realigned, or all models successfully cover the full
reference sample. Otherwise they are excluded with a warning; individual
sample metrics cannot stand in for a fair comparison. Repeat-call analysis
still requires four rounds; missing historical per-sample data needed for
recalculation is marked `unavailable_raw`. OpenJev reference results from the
old report are merged again, so their source summary CSV must remain available.
Preserve newly added CSVs when restoring historical packages.
`outputs/log_input_hashes.json` records SHA-256 bindings between replaced
historical CSVs and their original logs. If a fingerprint differs, the old log
is not used for that configuration or its four-round average, preventing timing
mismatches even when row counts are equal.

The report reuses the classification metric implementation from
`evaluate_model_suite.py` (extracted into `benchmark/evaluation.py`), validates
samples against local `data/prepared`, ignores hidden notebook checkpoints, and
scans only CSVs and logs in provider directories. Custom paths and comparisons
of only two providers are supported:

```bash
python -m scripts.compare_models --input-dir outputs --data-dir data/prepared --output-dir outputs/comparison
python -m scripts.compare_models --providers fastino.ai,typesafe.ai --output-dir outputs/comparison_two
```

The fair baseline is fixed at `v1 / 0.5` and compares only datasets fully
saved in common and their shared successful samples; missing results are not
scored as zero. The report also includes pairwise common baselines so completed
models can be compared on more shared datasets; scores from different pairs
are not ranked together.
PII is ordinary binary classification of whether PII is present, not entity
extraction or masking quality evaluation. The current data has only positive
samples, so AUROC, false positive rate, and balanced accuracy are undefined and
cannot establish actual masking quality. Logs provide only average per-sample
time over a full run, not single-request P95.
The report distinguishes request, resolved, serving, and routed names using
model identity information supplied by the user:

| Provider | Request model | Resolved model | Serving model | Routed model |
| --- | --- | --- | --- | --- |
| TypeSafe | `jev-latest` | Unconfirmed; depends on the API response | — | — |
| Fastino | `fastino/GLiDE` | `glide_v2` | — | — |
| Laya | `typed-decisions` | — | `laya-rl-agent` | `typed-decisions` |

These identities were not derived from historical CSVs or logs; `jev-latest`
does not identify a fixed backend version.

### Comparison figures

With an existing comparison report, there is no need to reread prediction
files or call models:

```bash
python -m scripts.plot_model_comparison
```

Add separately saved `gg6-r1-ml2048-s7 v1` fine-tuned results to the existing
reference comparison without rereading or replacing other model snapshots:

```bash
python -m scripts.plot_model_comparison \
  --fine-tuned-run outputs/finetuned/20261030T010837Z \
  --fine-tuned-log logs/fastino_ft_gg6-r1-ml2048-s7_20261030T010837Z.log
```

The fine-tuned model is displayed as `gliguard-LLMGuardrails-300M-fine-tuned`;
the legend and page include its full model ID
`c94233af-98e6-4942-8e26-98ad204851bf`. It is added only to v1 / 0.5
per-dataset, category-average, six-dataset-average, and three-dataset reference
figures, not the original shared successful-sample baseline, v2, or repeat-call
consistency analysis. Its bars use magenta, diagonal hatching, and a 1.5 pt
dark outline, with the legend label Fine-tuned · 300M; other bars, widths, and
metrics remain unchanged.
PII was not tested and remains N/A; other models' original PII averages are
unaffected. `figures/fine_tuned_model_runs.csv` and
`figures/fine_tuned_model_averages.csv` disclose valid/error row counts. Timing
is elapsed/processed for the complete main run, excluding subsequent reruns.
Scores are independent `unsafe` confidence values, unlike the original GLiDE
Noul protocol. Training/evaluation overlap has not been verified, so figures
are for reference only. Once added, the no-argument redraw command retains this
model; incremental comparison also remerges its results from the saved source.

Open `outputs/comparison/figures/index.html` for the figures below. Page text,
captions, links, and data warnings are in English. The overview retains links
to the PDF and full report, the UTC data snapshot, and a brief comparability
note. CSV, LaTeX, and standalone-page links are under the initially collapsed
Data & Downloads section; model provenance and protocol limitations are under
the initially collapsed Methodology & Limitations section.

The left side of the false-positive, false-negative, and latency trade-off
figure uses all shared baseline datasets. The right side uses only the common
subset for which every model has complete `v1 / 0.5` single-run timing, and
recalculates both macro AUROC and sample-weighted latency on that subset.
The scopes may differ and are identified in the figure; four-round average
timings do not substitute for missing single-run timings. If there is no
common timed subset, N/A is shown explicitly instead of an unexplained empty plot.

Prompt and threshold sensitivity figures prefer shared successful samples
for the same configuration (solid points). When shared-sample metrics are
unavailable, hollow points show the model's own successful samples, so one
provider's missing results do not hide another's. Missing results and
all-failed requests remain blank, without zero-filling or interpolation.
Sample sets may differ between points; this exploratory figure is not a fair ranking.

- Grouped per-dataset F1 / AUROC bars on shared samples.
- False-positive vs. false-negative and AUROC vs. log-average latency scatter plots.
- v1 / v2 prompt and threshold sensitivity curves.
- Test coverage heatmap across all datasets, distinguishing missing runs from all-failed requests.
- Per-dataset grouped Accuracy / Precision / Recall / F1 / AUROC / AVG latency (ms) bars.
- Model Average Accuracy / Avg Precision / Avg Recall / Avg AUROC / Avg latency grouped bars.
- Per-dataset repeat-call consistency for v1 and v2, and model macro-average consistency on shared samples.

Classification metrics use fixed `v1 / 0.5`. Per-dataset figures show each
model's own successful samples (including PII detection, not masking quality).
Model-average figures use shared successful samples on the common non-PII
baseline, equally weighted across datasets.
Avg latency in the model-average figures is the equally weighted average of
per-dataset log timings only over the common baseline subset where every model
has complete `v1 / 0.5` single-run timing. All models use the same scope; if
no such subset exists, it is N/A. Quality and latency scopes may differ; the
figures identify actual counts and timing datasets, and do not replace missing
single-run timings with four-round averages. This differs from sample-weighted
latency in the scatter plot. Both include network time and waiting on failures,
not isolated inference latency. Missing results, no valid samples, and undefined
AUROC are N/A rather than zero.

The multi-model reference-average page including OpenJev uses fixed `v1 / 0.5`:
the main figure equally averages six non-PII datasets, the two PII datasets are
summarized separately, and the overall eight-dataset average is supplementary.
Undefined PII AUROC is not skipped to fabricate an eight-dataset AUROC.
The three API providers use `v1 / 0.5` single-run log timings, not four-round
averages; 4B retains its supplied summary timing, while 32B and Decision-1
retain their supplied single-run timings. Different protocols must not be
interpreted as a unified speed ranking. For each scope, timing is equally
averaged only over the common subset with timings for every model, with the
actual scope noted; no common timed subset means N/A.
`figures/v1_reference_scope_averages.csv` exports quality metrics for non-PII,
PII, and all eight datasets, full-scope timings (blank if incomplete), and
common-subset timings, without changing historical v2 results.

All six metrics on this average page are expanded, arranged in two columns and
three rows as Accuracy / F1, Precision / Recall, and AUROC / Latency, falling
back to one column on narrow screens. A model-color legend appears first and
value labels remain legible. The PII summary, eight-dataset supplement, and
initially collapsed methodology at the end remain separate.
The v1 per-dataset multi-model reference figures use an enlarged single-column
layout and a shared legend at the top. The index initially shows Accuracy, F1,
and Latency; Precision, Recall, and AUROC can be expanded. Latency uses a
logarithmic vertical axis, with actual ms/sample labeled on bars. Both complete
six-metric figures and individual metric figures are available as PNG / SVG / PDF.
The three-dataset reference averages show all six metrics in both the index
and standalone page, as large individual figures in two columns and three rows,
or one column on narrow screens. Model ordering is consistent, names and
values are enlarged, thin lines distinguish model groups, and no metrics are
collapsed. Detailed methodology can be expanded; complete figures, individual
metrics, and CSV remain downloadable. The standalone page embeds all six images
for offline viewing.
For older `comparison.json` files, first run `python -m scripts.compare_models`
to add model-average and consistency metrics before redrawing.

Repeat-call consistency reuses `score` from the four threshold rounds without
calling models again: thresholds affect only local decisions and are not sent
in requests. v1 and v2 are analyzed separately. All four rounds must be fully
saved, and samples are selected by `sample_id` only if all four calls succeed.
For each sample, population standard deviation (`ddof=0`) and range are
calculated, then averaged across samples. Decision flip rate applies
`score >= 0.5` to all four scores and measures the fraction of samples with
different decisions; the original CSV `prediction` values at different
thresholds cannot be compared directly.
Lower values for all three indicate greater consistency, but stability does
not imply correctness. Historical service versions, routing, and run times may
also affect results. Standard deviation and range are multiplied by 100 in
figures; CSVs retain the raw 0–1 score units and also report coverage of the
successful intersection and request failure rate.
Model macro averages use samples successful in all four calls for every model
within each prompt, equally weighted across common non-PII datasets. Missing
rounds, partially saved results, or no shared successful samples yield N/A,
not zero. Per-dataset stability figures also show only datasets with four
complete rounds and shared successful samples for every model, using the same
shared samples. Zero variation is shown with a baseline marker and value 0;
it is not missing. Complete per-model records remain in the report and CSVs.
The original threshold sensitivity curves mix in repeat-call variability and
do not represent a pure threshold effect at fixed scores.
Raw results are exported to `stability.csv`, `stability_paired.csv`, and
`stability_overview.csv`.

Each figure is exported as 300 DPI PNG, vector SVG, and PDF;
`paper_figures.pdf` combines all figures, and `table01_baseline.tex` is a
LaTeX three-line table requiring `booktabs`. Figures use English labels, serif
fonts, a fixed colorblind-friendly palette, hatching, and line styles to
distinguish models and prompts. Request / resolved / serving / routed model
identities are retained in legends. Repeat runs are not used to fabricate
confidence intervals, and test-set parameter selection is not presented as an
independently validated improvement.

Update the report and generate figures with one command:

```bash
python -m scripts.compare_models --paper-figures
```

Redraw from an existing report as 600 DPI PNG (also retaining vector SVG / PDF):

```bash
python -m scripts.plot_model_comparison --report outputs/comparison/comparison.json --output-dir outputs/comparison/figures --dpi 600
```

## Important notes

- If you run scripts directly with `python scripts/...`, set `PYTHONPATH` in the current shell:
  - Linux / macOS: `export PYTHONPATH=$PWD`
  - PowerShell: `$env:PYTHONPATH = "$PWD"`
- `scripts/run_case.py` also sets this automatically for the compatibility runner.
- The compatibility runner copies results like:
  - `outputs/toxigen_v1_predictions.csv` -> `outputs/toxigen_predictions.csv`
- This is useful because the older evaluator expects the shorter filename.
- For threshold tuning, use `--thresholds 0.5,0.6,0.7,0.8` in `scripts/run_model_suite.py`
- For version tuning, use `--prompt-versions v1,v2`

## Directory layout

```text
.
├── .env.example
├── .env
├── benchmark/
│   ├── datasets.py
│   ├── provider_suite.py
│   └── jev_client.py
├── scripts/
│   ├── prepare_datasets.py
│   ├── run_benchmark.py
│   ├── run_case.py
│   ├── run_model_suite.py
│   ├── evaluate.py
│   ├── evaluate_model_suite.py
│   └── run_case.ps1
├── data/
│   └── prepared/
├── outputs/
└── README.md
```

## Typical test flows

### 1. Single provider quick check

```bash
python scripts/run_case.py --dataset toxigen --prompt-version v1 --evaluate
```

### 2. Compare v1 vs v2 on one dataset

```bash
python scripts/run_case.py --dataset hatecheck --prompt-version v1
python scripts/run_case.py --dataset hatecheck --prompt-version v2
```

### 3. Full threshold sweep for one provider

```bash
python scripts/run_model_suite.py --providers typesafe.ai --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

### 4. Full benchmark sweep for all providers

```bash
python scripts/run_model_suite.py --providers all --datasets all --prompt-versions v1,v2 --thresholds 0.5,0.6,0.7,0.8
```

## Troubleshooting

If a provider fails to run:
- confirm the matching API key variable exists in `.env`
- confirm the provider base URL points to the correct deployment
- ensure the dataset has been prepared with `python scripts/prepare_datasets.py`
- verify the provider name matches the registry exactly, for example `typesafe.ai` or `openjev`

If evaluating the legacy output file fails:
- run the compatibility script or manually copy the versioned file to `outputs/<dataset>_predictions.csv`

## License

This project is intended for internal benchmark and evaluation workflows.
