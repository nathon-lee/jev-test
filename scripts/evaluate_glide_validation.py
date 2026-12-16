import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import httpx

from benchmark.evaluation import evaluate_predictions
from benchmark.provider_suite import (
    LUNA_4500_DIR,
    _ensure_csv_field_size_limit,
    call_provider_with_metadata,
    prompt_for_dataset,
    resolve_api_key,
    resolve_base_url,
    resolve_provider,
)

TASKS = ("hmc", "jailbreak", "pii")
PROVIDERS = ("fastino-glide-choice", "fastino-glide-validation-ft")
THRESHOLD = 0.5


def read_samples(handle, source: str) -> list[tuple[str, int]]:
    _ensure_csv_field_size_limit()
    reader = csv.DictReader(handle)
    if reader.fieldnames != ["input", "label"]:
        raise ValueError(f"{source}: expected input,label columns")
    samples = []
    for index, row in enumerate(reader, 1):
        if None in row or not row["input"] or row["label"] not in ("0", "1"):
            raise ValueError(f"{source}: invalid input/label at record {index}")
        samples.append((row["input"], int(row["label"])))
    if not samples:
        raise ValueError(f"{source}: empty split")
    return samples


def load_validation(archive: Path) -> dict[str, list[tuple[str, int]]]:
    datasets = {}
    with zipfile.ZipFile(archive) as bundle:
        for task in TASKS:
            name = f"validation/{task}.csv"
            if bundle.namelist().count(name) != 1:
                raise ValueError(f"{archive}: expected exactly one {name}")
            with bundle.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                datasets[task] = read_samples(handle, name)
    return datasets


def paired_summary(labels, pairs):
    paired_indices = [i for i, pair in enumerate(pairs) if all(result[0] is not None for result in pair)]
    gold = [labels[i] for i in paired_indices]
    metrics = {}
    for col, provider in enumerate(PROVIDERS):
        scores = [pairs[i][col][0] for i in paired_indices]
        result = evaluate_predictions(gold, [int(score >= THRESHOLD) for score in scores], scores)
        errors = Counter(pair[col][1] for pair in pairs if pair[col][1] is not None)
        elapsed = [pair[col][2] for pair in pairs if pair[col][0] is not None]
        metrics[provider] = result | {
            "errors": dict(errors),
            "successful": len(elapsed),
            "mean_success_latency_ms": sum(elapsed) / len(elapsed) if elapsed else None,
        }
    baseline, tuned = (metrics[name] for name in PROVIDERS)
    return {
        "samples": len(labels),
        "paired_successful": len(gold),
        "paired_coverage": len(gold) / len(labels) if labels else None,
        "models": metrics,
        "delta_pp": {
            name: 100 * (tuned[name] - baseline[name])
            if tuned[name] is not None and baseline[name] is not None else None
            for name in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr", "balanced_accuracy")
        },
    }


def run_task(samples, task: str, api_key: str, base_url: str, workers: int):
    prompt = prompt_for_dataset(f"luna-remaining-{task}", "v1")
    with httpx.Client(trust_env=False) as client:
        def score_pair(text):
            results = []
            for provider in PROVIDERS:
                start = time.perf_counter()
                try:
                    score, _ = call_provider_with_metadata(
                        provider, prompt, text, api_key=api_key, base_url=base_url,
                        timeout=90.0, http_client=client,
                    )
                except httpx.HTTPStatusError as exc:
                    error = f"HTTP_{exc.response.status_code}"
                    results.append((None, error, None))
                except (httpx.RequestError, ValueError) as exc:
                    results.append((None, type(exc).__name__, None))
                else:
                    results.append((score, None, (time.perf_counter() - start) * 1000))
            return results

        # Fail before a full run if either model cannot score the first input.
        first = score_pair(samples[0][0])
        for provider, (_, error, _) in zip(PROVIDERS, first):
            if error is not None:
                raise RuntimeError(f"{task}: {provider} preflight failed ({error})")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return [first, *executor.map(score_pair, (text for text, _ in samples[1:]))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit or benchmark GLiDE before/after tuning on validation.zip.")
    parser.add_argument("--archive", type=Path, default=Path("/workspace/validation.zip"))
    parser.add_argument("--training-dir", type=Path, default=LUNA_4500_DIR,
                        help="Reference directory with hmc/train.csv, jailbreak/train.csv and pii/train.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--base-url", help="SystemOne API root; defaults to FASTINO_BASE_URL or the configured Fastino endpoint")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-approved-data", action="store_true",
                        help="Send CSV inputs only if approved for the selected endpoint; default is offline audit")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output is not None and args.output.exists():
        parser.error(f"output already exists: {args.output}")

    datasets = load_validation(args.archive)
    training = set()
    for task in TASKS:
        path = args.training_dir / task / "train.csv"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            training.update(text for text, _ in read_samples(handle, str(path)))

    api_key = resolve_api_key(PROVIDERS[0]) if args.run_approved_data else None
    if args.run_approved_data and not api_key:
        parser.error("set FASTINO_API_KEY in the environment before running inference")
    base_url = resolve_base_url(PROVIDERS[0], args.base_url)
    report = {
        "mode": "benchmark" if args.run_approved_data else "offline_audit",
        "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
        "training_reference": str(args.training_dir),
        "models": {name: resolve_provider(name)["model"] for name in PROVIDERS},
        "prompt_version": "v1",
        "threshold": THRESHOLD,
        "supports_pii_spans": False,
        "tasks": {},
    }
    incomplete = False
    for task, samples in datasets.items():
        clean_indices = [i for i, (text, _) in enumerate(samples) if text not in training]
        labels = [label for _, label in samples]
        result = {
            "samples": len(samples),
            "positives": sum(labels),
            "exact_training_overlap": len(samples) - len(clean_indices),
            "without_exact_training_overlap": len(clean_indices),
            "without_exact_training_overlap_positives": sum(labels[i] for i in clean_indices),
        }
        if api_key:
            print(f"Running {task}: {len(samples)} paired requests per model", flush=True)
            pairs = run_task(samples, task, api_key, base_url, args.workers)
            result["full"] = paired_summary(labels, pairs)
            result["without_exact_overlap"] = paired_summary(
                [labels[i] for i in clean_indices], [pairs[i] for i in clean_indices],
            )
            incomplete |= result["full"]["paired_successful"] < len(samples)
        report["tasks"][task] = result

    serialized = json.dumps(report, indent=2, allow_nan=False)
    if args.output is None:
        print(serialized)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
        print(f"Saved {args.output}")
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())
