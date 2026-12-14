import argparse
import csv
import math
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
except ImportError:  # pragma: no cover - fallback for lightweight environments without numpy/pandas
    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]

from benchmark.evaluation import evaluate_predictions
from benchmark.provider_suite import _ensure_csv_field_size_limit, normalize_provider_name

OUTPUT_DIR = Path("outputs")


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


def iter_csv_files(provider: str | None = None, output_dir: Path | None = None) -> list[Path]:
    base = OUTPUT_DIR if output_dir is None else output_dir
    if not base.exists():
        return []
    files: list[Path] = []
    if provider is None:
        for child in sorted(base.iterdir()):
            if child.is_dir() and not (child / "comparison.json").exists():
                files.extend(sorted(child.glob("*.csv")))
    else:
        candidates = [base / provider]
        normalized = normalize_provider_name(provider)
        if normalized != provider:
            candidates.append(base / normalized)
        for provider_dir in candidates:
            if provider_dir.exists() and not (provider_dir / "comparison.json").exists():
                files.extend(sorted(provider_dir.glob("*.csv")))
                break
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all provider benchmark results across datasets, prompt versions, and thresholds.")
    parser.add_argument("--provider", default=None, help="Optional provider name, e.g. fastino-gliner2-large-v1")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional output root directory (default: outputs)")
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
        return

    def _fmt(val: object) -> str:
        if val is None:
            return "NaN"
        if isinstance(val, float):
            return f"{val:.6f}"
        return str(val)

    formatted_rows = [[_fmt(row.get(col)) for col in cols] for row in results]
    widths = [max(len(col), *(len(r[idx]) for r in formatted_rows)) for idx, col in enumerate(cols)]
    print("  ".join(col.rjust(widths[idx]) if idx > 0 else col.ljust(widths[idx]) for idx, col in enumerate(cols)))
    for r in formatted_rows:
        print("  ".join(cell.rjust(widths[idx]) if idx > 0 else cell.ljust(widths[idx]) for idx, cell in enumerate(r)))


if __name__ == "__main__":
    main()
