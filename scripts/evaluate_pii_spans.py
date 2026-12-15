"""Evaluate true PII entity span extraction ([start, end) character offsets) on Fastino GLiNER models."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import httpx

from benchmark.pooling_pii import Sample, load_samples, percentile, span_metrics, validate_span
from benchmark.provider_suite import (
    FASTINO_GLINER2_PII_ENTITIES,
    FASTINO_PII_SPAN_COMPARE_PROVIDERS,
    _parse_fastino_chat_content,
    _post_fastino_chat_completions,
    normalize_provider_name,
    resolve_api_key,
    resolve_base_url,
    resolve_provider,
)

AI4PRIVACY_LABEL_MAP: dict[str, str] = {
    "GIVENNAME": "given_name",
    "SURNAME": "surname",
    "TITLE": "title",
    "EMAIL": "email",
    "TELEPHONENUM": "phone_number",
    "BUILDINGNUM": "building_number",
    "STREET": "street",
    "CITY": "city",
    "ZIPCODE": "zipcode",
    "DATE": "date",
    "AGE": "age",
    "GENDER": "gender",
    "SEX": "sex",
    "TAXNUM": "tax_identification_number",
    "CREDITCARDNUMBER": "credit_card_number",
    "DRIVERLICENSENUM": "driver_license_number",
    "IDCARDNUM": "national_id_number",
    "SOCIALNUM": "social_security_number",
    "PASSPORTNUM": "passport_number",
}


def extract_gliner_chat_spans(
    text: str,
    entity_labels: list[str],
    *,
    model: str,
    api_key: str,
    base_url: str,
    api_threshold: float = 0.1,
    eval_threshold: float = 0.5,
    timeout: float = 90.0,
    http_client: httpx.Client | None = None,
) -> list[tuple[str, int, int, float]]:
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "schema": {"entities": list(entity_labels)},
        "threshold": api_threshold,
        "include_confidence": True,
        "include_spans": True,
        "store": False,
    }
    raw = _post_fastino_chat_completions(url, api_key, payload, timeout, http_client=http_client)
    content = _parse_fastino_chat_content(raw, model, f"Fastino {model}")
    entities = content.get("entities")
    if isinstance(entities, dict):
        groups = [entities]
    elif isinstance(entities, list) and all(isinstance(g, dict) for g in entities):
        groups = entities
    else:
        raise ValueError("Fastino GLiNER response requires 'entities' dict or list of dicts.")

    allowed = set(entity_labels)
    spans: list[tuple[str, int, int, float]] = []
    for group in groups:
        if not set(group).issubset(allowed):
            raise ValueError("Fastino GLiNER returned entity labels outside requested schema.")
        for label, items in group.items():
            if not isinstance(items, list):
                raise ValueError("Entity category must map to a list.")
            for item in items:
                if not isinstance(item, dict):
                    raise ValueError("Entity item must be an object.")
                start, end = validate_span(text, item, "text")
                conf = item.get("confidence")
                if (
                    isinstance(conf, bool)
                    or not isinstance(conf, (int, float))
                    or not math.isfinite(conf)
                    or not 0 <= conf <= 1
                ):
                    raise ValueError("Entity confidence must be a finite number in [0, 1].")
                if float(conf) >= eval_threshold:
                    spans.append((label, start, end, float(conf)))
    return spans


def _char_mask(length: int, spans: set[tuple[Any, ...]]) -> set[int]:
    positions: set[int] = set()
    for span in spans:
        start, end = span[-2], span[-1]
        for pos in range(max(0, start), min(length, end)):
            positions.add(pos)
    return positions


def evaluate_provider_on_gold_spans(
    provider_name: str,
    samples: list[Sample],
    entity_labels: list[str],
    *,
    schema_name: str,
    eval_threshold: float = 0.5,
    concurrency: int = 8,
    timeout: float = 90.0,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    normalized = normalize_provider_name(provider_name)
    spec = resolve_provider(normalized)
    if not spec.get("supports_pii_spans", False):
        raise ValueError(f"Provider '{normalized}' does not support PII entity span detection.")
    resolved_key = resolve_api_key(normalized, api_key)
    if not resolved_key:
        raise RuntimeError(f"Missing FASTINO_API_KEY for provider '{normalized}'.")
    resolved_url = resolve_base_url(normalized, base_url)
    model = spec["model"]

    limits = httpx.Limits(max_connections=max(4, concurrency), max_keepalive_connections=max(4, concurrency))
    start_wall = time.perf_counter()
    with httpx.Client(timeout=timeout, limits=limits) as client:
        def _eval_sample(sample: Sample) -> dict[str, Any]:
            t0 = time.perf_counter()
            try:
                pred_raw = extract_gliner_chat_spans(
                    sample.text,
                    entity_labels,
                    model=model,
                    api_key=resolved_key,
                    base_url=resolved_url,
                    api_threshold=min(0.1, eval_threshold),
                    eval_threshold=eval_threshold,
                    timeout=timeout,
                    http_client=client,
                )
                pred_typed = {(lbl, s, e) for lbl, s, e, _ in pred_raw}
                return {
                    "sample_id": sample.sample_id,
                    "length": len(sample.text),
                    "gold": set(sample.gold),
                    "pred": pred_typed,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "error": "",
                }
            except Exception as exc:
                return {
                    "sample_id": sample.sample_id,
                    "length": len(sample.text),
                    "gold": set(sample.gold),
                    "pred": set(),
                    "latency_ms": None,
                    "error": repr(exc),
                }

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(_eval_sample, samples))
    wall_s = time.perf_counter() - start_wall

    good = [r for r in rows if not r["error"]]
    typed_tp = typed_fp = typed_fn = 0
    untyped_tp = untyped_fp = untyped_fn = 0
    char_tp = char_fp = char_fn = 0

    for r in good:
        gold_typed: set[tuple[str, int, int]] = r["gold"]
        pred_typed: set[tuple[str, int, int]] = r["pred"]
        typed_tp += len(gold_typed & pred_typed)
        typed_fp += len(pred_typed - gold_typed)
        typed_fn += len(gold_typed - pred_typed)

        gold_bounds = {(s, e) for _, s, e in gold_typed}
        pred_bounds = {(s, e) for _, s, e in pred_typed}
        untyped_tp += len(gold_bounds & pred_bounds)
        untyped_fp += len(pred_bounds - gold_bounds)
        untyped_fn += len(gold_bounds - pred_bounds)

        gold_chars = _char_mask(r["length"], gold_bounds)
        pred_chars = _char_mask(r["length"], pred_bounds)
        char_tp += len(gold_chars & pred_chars)
        char_fp += len(pred_chars - gold_chars)
        char_fn += len(gold_chars - pred_chars)

    typed_m = span_metrics(typed_tp, typed_fp, typed_fn)
    untyped_m = span_metrics(untyped_tp, untyped_fp, untyped_fn)
    char_m = span_metrics(char_tp, char_fp, char_fn)
    latencies = [float(r["latency_ms"]) for r in good if r["latency_ms"] is not None]

    return {
        "provider": normalized,
        "model": model,
        "schema_name": schema_name,
        "threshold": eval_threshold,
        "samples": len(rows),
        "valid": len(good),
        "error": len(rows) - len(good),
        "typed_span_precision": typed_m["precision"],
        "typed_span_recall": typed_m["recall"],
        "typed_span_f1": typed_m["f1"],
        "boundary_span_precision": untyped_m["precision"],
        "boundary_span_recall": untyped_m["recall"],
        "boundary_span_f1": untyped_m["f1"],
        "char_precision": char_m["precision"],
        "char_recall": char_m["recall"],
        "char_f1": char_m["f1"],
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else None,
        "p95_latency_ms": percentile(latencies, 0.95),
        "wall_seconds": round(wall_s, 3),
        "errors": dict(Counter(r["error"] for r in rows if r["error"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exact [start, end) PII entity span localization.")
    parser.add_argument(
        "--providers",
        default=",".join(FASTINO_PII_SPAN_COMPARE_PROVIDERS),
        help="Comma-separated span-capable providers",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("data/pii-masking-nano-1k/data/validation.jsonl"),
        help="JSONL/CSV dataset with source_text and privacy_mask gold character spans",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Entity span confidence threshold")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent requests per model")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/remaining_5500_eval/pii_gold_spans"))
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    samples, mapping = load_samples(args.dataset_path, AI4PRIVACY_LABEL_MAP)
    ai4p_entities = sorted(set(mapping.values()))
    prod_entities = list(FASTINO_GLINER2_PII_ENTITIES)

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []

    for schema_name, entity_list in (
        ("ai4privacy_19_exact", ai4p_entities),
        ("production_16_pii", prod_entities),
    ):
        for provider in providers:
            print(f"=== Span Eval | provider={provider} | schema={schema_name} | threshold={args.threshold} ===")
            summary = evaluate_provider_on_gold_spans(
                provider,
                samples,
                entity_list,
                schema_name=schema_name,
                eval_threshold=args.threshold,
                concurrency=args.concurrency,
                api_key=args.api_key or os.getenv("FASTINO_API_KEY"),
            )
            all_summaries.append(summary)
            print(
                f"  valid={summary['valid']}/{summary['samples']} | "
                f"typed_F1={summary['typed_span_f1']:.4f} | "
                f"boundary_F1={summary['boundary_span_f1']:.4f} | "
                f"char_F1={summary['char_f1']:.4f} | "
                f"mean_ms={summary['mean_latency_ms']:.1f}"
            )

    json_path = args.output_dir / "pii_gold_span_summary.json"
    csv_path = args.output_dir / "pii_gold_span_summary.csv"
    json_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = [
        "provider",
        "model",
        "schema_name",
        "threshold",
        "samples",
        "valid",
        "error",
        "typed_span_precision",
        "typed_span_recall",
        "typed_span_f1",
        "boundary_span_precision",
        "boundary_span_recall",
        "boundary_span_f1",
        "char_precision",
        "char_recall",
        "char_f1",
        "mean_latency_ms",
        "p95_latency_ms",
        "wall_seconds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in all_summaries:
            writer.writerow({k: row.get(k) for k in cols})
    print(f"\nSaved gold span summaries to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
