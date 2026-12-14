import argparse
import csv
import math
import re
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - fallback for lightweight environments without numpy/pandas
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]

from benchmark.evaluation import evaluate_predictions
from benchmark.provider_suite import (
    FASTINO_PROVIDER_GROUPS,
    _ensure_csv_field_size_limit,
    normalize_provider_name,
)

OUTPUT_DIR = Path("outputs")
_STEM_RE = re.compile(r"^(?P<dataset>.+)_(?P<prompt>v\d+)_t(?P<threshold>[0-9.]+)$")


def _percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * 0.95
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo))


def summarize_file(path: Path) -> dict:
    if pd is not None and np is not None:
        df = pd.read_csv(path)
        valid = df[df["error"].fillna("") == ""].copy()
        y_true = valid["label"].astype(int)
        y_pred = valid["prediction"].astype(int)
        y_score = valid["score"].astype(float)
        latency = valid["latency_ms"].dropna() if "latency_ms" in valid.columns else pd.Series(dtype=float)

        metrics = {
            "file": str(path),
            "rows": len(df),
            "valid": len(valid),
            "error": len(df) - len(valid),
            **evaluate_predictions(y_true, y_pred, y_score),
            "mean_latency_ms": latency.mean() if not latency.empty else None,
            "p95_latency_ms": np.percentile(latency, 95) if not latency.empty else None,
        }
        return metrics

    _ensure_csv_field_size_limit()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    valid_rows = [r for r in all_rows if (r.get("error") or "") == ""]
    y_true_list = [int(float(r["label"])) for r in valid_rows]
    y_pred_list = [int(float(r["prediction"])) for r in valid_rows]
    y_score_list = [float(r["score"]) for r in valid_rows]
    latencies = [
        float(r["latency_ms"])
        for r in valid_rows
        if r.get("latency_ms") not in (None, "")
    ]
    return {
        "file": str(path),
        "rows": len(all_rows),
        "valid": len(valid_rows),
        "error": len(all_rows) - len(valid_rows),
        **evaluate_predictions(y_true_list, y_pred_list, y_score_list),
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        "p95_latency_ms": _percentile_95(latencies),
    }


def _expand_provider_selector(provider: str | None) -> list[str] | None:
    if provider is None:
        return None
    expanded: list[str] = []
    for raw_part in provider.split(","):
        part = raw_part.strip()
        if not part:
            continue
        group_key = part.lower()
        if group_key in FASTINO_PROVIDER_GROUPS:
            for item in FASTINO_PROVIDER_GROUPS[group_key]:
                if item not in expanded:
                    expanded.append(item)
            continue
        if part not in expanded:
            expanded.append(part)
    return expanded or None


def iter_csv_files(provider: str | None = None, output_dir: Path | None = None) -> list[Path]:
    base = OUTPUT_DIR if output_dir is None else output_dir
    if not base.exists():
        return []
    files: list[Path] = []
    selected = _expand_provider_selector(provider)
    if selected is None:
        for child in sorted(base.iterdir()):
            if child.is_dir() and not (child / "comparison.json").exists():
                files.extend(sorted(child.glob("*.csv")))
    else:
        seen_dirs: set[Path] = set()
        for item in selected:
            candidates = [base / item]
            normalized = normalize_provider_name(item)
            if normalized != item:
                candidates.append(base / normalized)
            for provider_dir in candidates:
                if (
                    provider_dir not in seen_dirs
                    and provider_dir.exists()
                    and not (provider_dir / "comparison.json").exists()
                ):
                    seen_dirs.add(provider_dir)
                    files.extend(sorted(provider_dir.glob("*.csv")))
                    break
    return files


def _is_finite_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _mean_or_none(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _parse_file_meta(file_str: str) -> tuple[str, str, str, str]:
    p = Path(file_str)
    provider = p.parent.name
    match = _STEM_RE.match(p.stem)
    if match:
        return provider, match.group("dataset"), match.group("prompt"), match.group("threshold")
    return provider, p.stem, "", ""


def build_comparison_tables(results: list[dict]) -> tuple[list[dict], list[dict]]:
    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "mean_latency_ms",
        "p95_latency_ms",
    ]
    by_dataset: dict[str, list[dict]] = {}
    by_provider: dict[tuple[str, str, str], list[dict]] = {}

    for row in results:
        provider, dataset, prompt, threshold = _parse_file_meta(str(row["file"]))
        enriched = {
            "provider": provider,
            "dataset": dataset,
            "prompt_version": prompt,
            "threshold": threshold,
            **row,
        }
        by_dataset.setdefault(dataset, []).append(enriched)
        by_provider.setdefault((provider, prompt, threshold), []).append(enriched)

    def _rank_key(item: dict) -> tuple[float, float, float]:
        f1 = float(item["f1"]) if _is_finite_num(item.get("f1")) else -1.0
        auroc = float(item["auroc"]) if _is_finite_num(item.get("auroc")) else -1.0
        lat = float(item["mean_latency_ms"]) if _is_finite_num(item.get("mean_latency_ms")) else float("inf")
        return (-f1, -auroc, lat)

    per_dataset_rows: list[dict] = []
    for dataset in sorted(by_dataset):
        ranked = sorted(by_dataset[dataset], key=_rank_key)
        for idx, item in enumerate(ranked, start=1):
            per_dataset_rows.append(
                {
                    "dataset": dataset,
                    "rank": idx,
                    "provider": item["provider"],
                    "rows": item["rows"],
                    "valid": item["valid"],
                    "error": item["error"],
                    **{k: item.get(k) for k in metric_keys},
                }
            )

    leaderboard_rows: list[dict] = []
    for (provider, prompt, threshold), items in by_provider.items():
        agg: dict[str, object] = {
            "provider": provider,
            "prompt_version": prompt,
            "threshold": threshold,
            "datasets": len(items),
            "rows": sum(int(x["rows"]) for x in items),
            "valid": sum(int(x["valid"]) for x in items),
            "error": sum(int(x["error"]) for x in items),
        }
        for k in metric_keys:
            vals = [float(x[k]) for x in items if _is_finite_num(x.get(k))]
            agg[k] = _mean_or_none(vals)
        leaderboard_rows.append(agg)

    leaderboard_rows.sort(key=_rank_key)
    for idx, item in enumerate(leaderboard_rows, start=1):
        item["rank"] = idx

    return per_dataset_rows, leaderboard_rows


def _print_table(rows: list[dict], cols: list[str], left_align_cols: set[str] | None = None) -> None:
    if not rows:
        return
    left_cols = left_align_cols or {cols[0]}

    def _fmt(val: object) -> str:
        if val is None:
            return "NaN"
        if isinstance(val, float):
            if math.isnan(val):
                return "NaN"
            return f"{val:.6f}"
        return str(val)

    formatted_rows = [[_fmt(row.get(col)) for col in cols] for row in rows]
    widths = [max(len(col), *(len(r[idx]) for r in formatted_rows)) for idx, col in enumerate(cols)]
    print(
        "  ".join(
            col.ljust(widths[idx]) if col in left_cols else col.rjust(widths[idx])
            for idx, col in enumerate(cols)
        )
    )
    for r in formatted_rows:
        print(
            "  ".join(
                cell.ljust(widths[idx]) if cols[idx] in left_cols else cell.rjust(widths[idx])
                for idx, cell in enumerate(r)
            )
        )


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in cols})


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all provider benchmark results across datasets, prompt versions, and thresholds.")
    parser.add_argument("--provider", default=None, help="Optional provider name, comma-separated list, or group (e.g. fastino-models)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output root directory (default: outputs)")
    parser.add_argument("--compare", action="store_true", help="Print per-dataset rankings and overall model leaderboard")
    parser.add_argument("--save-csv", action="store_true", help="Write evaluation_summary.csv and model_leaderboard.csv into output-dir")
    args = parser.parse_args()

    csv_files = iter_csv_files(args.provider, output_dir=args.output_dir)
    results = [summarize_file(path) for path in csv_files]

    if not results:
        print("No CSV results found in outputs.")
        return

    cols = [
        "file",
        "rows",
        "valid",
        "error",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "mean_latency_ms",
        "p95_latency_ms",
    ]
    if pd is not None:
        summary = pd.DataFrame(results)
        print(summary[cols].to_string(index=False))
    else:
        _print_table(results, cols, left_align_cols={"file"})

    distinct_providers = {_parse_file_meta(str(r["file"]))[0] for r in results}
    per_dataset_rows, leaderboard_rows = build_comparison_tables(results)

    per_ds_cols = [
        "dataset",
        "rank",
        "provider",
        "rows",
        "valid",
        "error",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "mean_latency_ms",
        "p95_latency_ms",
    ]
    lb_cols = [
        "rank",
        "provider",
        "datasets",
        "rows",
        "valid",
        "error",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "mean_latency_ms",
        "p95_latency_ms",
    ]

    if args.compare or len(distinct_providers) > 1:
        print("\n=== Per-Dataset Model Comparison (sorted by F1 desc, AUROC desc) ===")
        _print_table(per_dataset_rows, per_ds_cols, left_align_cols={"dataset", "provider"})
        print("\n=== Overall Model Leaderboard (Macro-Average across Datasets, sorted by F1 desc) ===")
        _print_table(leaderboard_rows, lb_cols, left_align_cols={"provider"})
        if leaderboard_rows:
            best = leaderboard_rows[0]
            best_f1 = f"{float(best['f1']):.6f}" if _is_finite_num(best.get("f1")) else "NaN"
            best_auroc = f"{float(best['auroc']):.6f}" if _is_finite_num(best.get("auroc")) else "NaN"
            best_lat = (
                f"{float(best['mean_latency_ms']):.2f} ms"
                if _is_finite_num(best.get("mean_latency_ms"))
                else "NaN"
            )
            print(
                f"\nBest overall model by Macro-F1: {best['provider']} "
                f"(F1={best_f1}, AUROC={best_auroc}, MeanLatency={best_lat}, "
                f"Valid={best['valid']}/{best['rows']})"
            )

    if args.save_csv:
        target_root = OUTPUT_DIR if args.output_dir is None else args.output_dir
        summary_path = target_root / "evaluation_summary.csv"
        per_ds_path = target_root / "per_dataset_comparison.csv"
        lb_path = target_root / "model_leaderboard.csv"
        _write_csv(summary_path, results, cols)
        _write_csv(per_ds_path, per_dataset_rows, per_ds_cols)
        _write_csv(lb_path, leaderboard_rows, lb_cols)
        print(f"\nSaved summary CSVs to: {summary_path}, {per_ds_path}, {lb_path}")


if __name__ == "__main__":
    main()
