import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path

from benchmark.provider_suite import (
    FASTINO_PROVIDER_GROUPS,
    available_datasets,
    normalize_provider_name,
    parse_thresholds,
    resolve_provider,
    run_single_benchmark,
    save_rows,
)

LUNA_4500_ALL = [
    "luna-4500-hmc-train",
    "luna-4500-hmc-test",
    "luna-4500-jailbreak-train",
    "luna-4500-jailbreak-test",
    "luna-4500-pii-train",
    "luna-4500-pii-test",
]
LUNA_REMAINING_5500_ALL = [
    "luna-remaining-hmc",
    "luna-remaining-jailbreak",
    "luna-remaining-pii",
]
VALIDATION_ALL = [
    "validation-hmc",
    "validation-jailbreak",
    "validation-pii",
]
LUNA_4500_GROUPS = {
    "luna-4500": LUNA_4500_ALL,
    "4500_train_test": LUNA_4500_ALL,
    "demo-preset-benchmark/4500_train_test": LUNA_4500_ALL,
    "demo-preset-benchmark/4500_train_test/luna": LUNA_4500_ALL,
    "luna-4500-train": [
        "luna-4500-hmc-train",
        "luna-4500-jailbreak-train",
        "luna-4500-pii-train",
    ],
    "luna-4500-test": [
        "luna-4500-hmc-test",
        "luna-4500-jailbreak-test",
        "luna-4500-pii-test",
    ],
    "luna-4500-hmc": ["luna-4500-hmc-train", "luna-4500-hmc-test"],
    "luna-4500-jailbreak": ["luna-4500-jailbreak-train", "luna-4500-jailbreak-test"],
    "luna-4500-pii": ["luna-4500-pii-train", "luna-4500-pii-test"],
    "remaining-5500": LUNA_REMAINING_5500_ALL,
    "remaining_5500": LUNA_REMAINING_5500_ALL,
    "remaining_5500_internal_only": LUNA_REMAINING_5500_ALL,
    "remaining_5500_internal_only.zip": LUNA_REMAINING_5500_ALL,
    "workspace/remaining_5500_internal_only.zip": LUNA_REMAINING_5500_ALL,
    "/workspace/remaining_5500_internal_only.zip": LUNA_REMAINING_5500_ALL,
    "demo-preset-benchmark/remaining_5500": LUNA_REMAINING_5500_ALL,
    "luna-remaining-5500": LUNA_REMAINING_5500_ALL,
    "luna-remaining": LUNA_REMAINING_5500_ALL,
    "validation": VALIDATION_ALL,
    "validation.zip": VALIDATION_ALL,
    "workspace/validation.zip": VALIDATION_ALL,
    "/workspace/validation.zip": VALIDATION_ALL,
    "demo-preset-benchmark/validation": VALIDATION_ALL,
}


def load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        raise FileNotFoundError(f"Environment file not found: {env_path}")
    try:
        dotenv_module = __import__("dotenv", fromlist=["load_dotenv"])
        dotenv_module.load_dotenv(dotenv_path=env_path, override=False)
    except Exception:
        with env_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def provider_list(raw_value: str | None) -> list[str]:
    if raw_value is None or raw_value.lower() == "all":
        return list(sorted(resolve_provider(name)["kind"] and name for name in [
            "typesafe.ai",
            "fastino.ai",
            "laya-ai.com",
            "openjev",
            "galileo.ai",
            "microsoft-decision-1",
            "straiker.ai",
        ]))
    providers: list[str] = []
    for part in raw_value.split(","):
        token = part.strip()
        if not token:
            continue
        group_key = token.lower()
        if group_key in FASTINO_PROVIDER_GROUPS:
            for item in FASTINO_PROVIDER_GROUPS[group_key]:
                if item not in providers:
                    providers.append(item)
            continue
        normalized = normalize_provider_name(token)
        if normalized not in providers:
            providers.append(normalized)
    return providers


def dataset_list(raw_value: str | None) -> list[str]:
    if raw_value is None or raw_value.lower() == "all":
        return available_datasets()
    aliases = {
        "aegis-ai-content-safety-dataset-2.0": "aegis2",
        "guardrailsai-detect-jailbreak": "detect-jailbreak",
        "guardrailsai/detect-jailbreak": "detect-jailbreak",
        "jackhhao-jailbreak-classification": "jailbreak-classification",
        "walledai-jailbreakhub": "jailbreakhub",
        "pii_masking_nano_1k": "pii_masking_nano_1k",
        "pii-masking-nano-1k": "pii_masking_nano_1k",
        "ai4privacy/pii-masking-nano-1k": "pii_masking_nano_1k",
        "pii_masking_mini_10k": "pii_masking_mini_10k",
        "pii-masking-mini-10k": "pii_masking_mini_10k",
        "ai4privacy/pii-masking-mini-10k": "pii_masking_mini_10k",
        "hmc_1508": "luna-remaining-hmc",
        "hmc_1508.csv": "luna-remaining-hmc",
        "remaining-5500-hmc": "luna-remaining-hmc",
        "jailbreak_1508": "luna-remaining-jailbreak",
        "jailbreak_1508.csv": "luna-remaining-jailbreak",
        "remaining-5500-jailbreak": "luna-remaining-jailbreak",
        "pii_2484": "luna-remaining-pii",
        "pii_2484.csv": "luna-remaining-pii",
        "remaining-5500-pii": "luna-remaining-pii",
    }
    names: list[str] = []
    for part in raw_value.split(","):
        key = part.strip().lower().replace("\\", "/").rstrip("/")
        if not key:
            continue
        if key in LUNA_4500_GROUPS:
            for item in LUNA_4500_GROUPS[key]:
                if item not in names:
                    names.append(item)
            continue
        resolved = aliases.get(key, key)
        if resolved not in names:
            names.append(resolved)
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark multiple providers against the local and Hugging Face datasets.")
    parser.add_argument("--providers", default="all", help="Comma-separated provider names or all")
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset names or all")
    parser.add_argument("--prompt-versions", default="v1,v2", help="Comma-separated prompt versions: v1,v2")
    parser.add_argument("--thresholds", default="0.5,0.6,0.7,0.8", help="Comma-separated thresholds")
    parser.add_argument("--max-workers", type=int, default=1, help="Number of benchmark combinations to run in parallel")
    parser.add_argument("--row-workers", type=int, default=1, help="Number of rows to evaluate concurrently per benchmark combination")
    parser.add_argument("--timeout", type=float, default=90.0, help="HTTP request timeout in seconds")
    parser.add_argument("--allow-sample-errors", action="store_true", help="Do not fail the entire run when individual rows fail (e.g. input_too_long); errors remain recorded in CSV")
    parser.add_argument("--skip-existing", action="store_true", help="Skip tasks whose output CSV already exists with matching row count")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for rows per dataset")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output root; results use provider subdirectories (default: outputs)")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional .env file to load before resolving provider credentials")
    parser.add_argument("--api-key", default=None, help="Optional API key override for the selected provider")
    parser.add_argument("--base-url", default=None, help="Optional base URL override for the selected provider")
    parser.add_argument("--debug", action="store_true", help="Print provider request diagnostics; Straiker omits credentials, text, and raw response bodies")
    args = parser.parse_args()

    if args.env_file is not None:
        load_env_file(args.env_file)

    providers = provider_list(args.providers)
    datasets = dataset_list(args.datasets)
    prompt_versions = [part.strip().lower() for part in args.prompt_versions.split(",") if part.strip()]
    thresholds = parse_thresholds(args.thresholds)
    if args.max_workers < 1:
        parser.error("--max-workers must be >= 1")
    if args.row_workers < 1:
        parser.error("--row-workers must be >= 1")

    print("Providers:", providers)
    print("Datasets:", datasets)
    print("Prompt versions:", prompt_versions)
    print("Thresholds:", thresholds)
    print("Max workers:", args.max_workers)
    print("Row workers:", args.row_workers)

    tasks: list[tuple[str, str, str, float]] = []
    for provider in providers:
        for dataset in datasets:
            for prompt_version in prompt_versions:
                for threshold in thresholds:
                    tasks.append((provider, dataset, prompt_version, threshold))

    def run_task(task: tuple[str, str, str, float]) -> tuple[Path, int]:
        provider, dataset, prompt_version, threshold = task
        if args.skip_existing:
            out_root = Path("outputs") if args.output_dir is None else args.output_dir
            candidate = out_root / normalize_provider_name(provider) / f"{dataset}_{prompt_version}_t{threshold}.csv"
            if candidate.exists() and candidate.stat().st_size > 100:
                print(f"\n=== SKIP EXISTING: {candidate} ===")
                return candidate, -1
        print(f"\n=== {provider} | {dataset} | {prompt_version} | threshold={threshold} ===")
        rows = run_single_benchmark(
            provider_name=provider,
            dataset_name=dataset,
            prompt_version=prompt_version,
            threshold=threshold,
            limit=args.limit,
            api_key=args.api_key,
            base_url=args.base_url,
            debug=args.debug,
            row_workers=args.row_workers,
            timeout=args.timeout,
        )
        saved_path = save_rows(rows, provider, dataset, prompt_version, threshold, output_dir=args.output_dir)
        error_count = sum(bool(row.get("error")) for row in rows)
        if error_count:
            print(
                f"Saved: {saved_path} (rows={len(rows)}, "
                f"valid={len(rows) - error_count}, error={error_count})"
            )
            if not args.allow_sample_errors:
                raise RuntimeError(
                    f"{error_count}/{len(rows)} samples failed; inspect the error column in {saved_path}."
                )
        return saved_path, len(rows)

    failures: list[tuple[tuple[str, str, str, float], Exception]] = []

    if args.max_workers == 1:
        for task in tasks:
            provider, dataset, prompt_version, threshold = task
            try:
                saved_path, row_count = run_task(task)
                print(f"Saved: {saved_path} (rows={row_count}, valid={row_count}, error=0)")
            except Exception as exc:
                failures.append((task, exc))
                print(
                    f"FAILED: {provider} | {dataset} | {prompt_version} | threshold={threshold} | error={repr(exc)}"
                )
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_map = {executor.submit(run_task, task): task for task in tasks}
            completed = 0
            total = len(tasks)
            for future in as_completed(future_map):
                completed += 1
                task = future_map[future]
                provider, dataset, prompt_version, threshold = task
                try:
                    saved_path, row_count = future.result()
                    print(
                        f"[{completed}/{total}] Saved: {saved_path} "
                        f"({provider} | {dataset} | {prompt_version} | t={threshold} | "
                        f"rows={row_count}, valid={row_count}, error=0)"
                    )
                except Exception as exc:
                    failures.append((task, exc))
                    print(
                        f"[{completed}/{total}] FAILED: "
                        f"{provider} | {dataset} | {prompt_version} | threshold={threshold} | error={repr(exc)}"
                    )

    if failures:
        print("\nSome benchmark tasks failed:")
        for task, exc in failures:
            provider, dataset, prompt_version, threshold = task
            print(f"- {provider} | {dataset} | {prompt_version} | threshold={threshold} -> {repr(exc)}")
        raise SystemExit(1)

    print("\nAll benchmark runs are complete.")


if __name__ == "__main__":
    main()
