"""Generate comprehensive before/after fine-tuning report on remaining_5500 and PII dual-mode benchmarks."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

from benchmark.evaluation import evaluate_predictions
from benchmark.provider_suite import _ensure_csv_field_size_limit
from scripts.evaluate_model_suite import build_comparison_tables, summarize_file

MODEL_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": 1,
        "family": "GLiDE (SystemOne)",
        "endpoint": "POST /v1/systemone",
        "baseline_provider": "fastino-glide-choice",
        "baseline_model": "fastino/glide",
        "finetuned_provider": "fastino-glide-ft",
        "finetuned_model": "a4102c2f-3437-4829-855d-064435bdac23",
        "supports_pii_spans": False,
        "pii_cls_baseline": "fastino-glide-choice",
        "pii_cls_finetuned": "fastino-glide-ft",
        "pii_span_baseline": None,
        "pii_span_finetuned": None,
        "span_support_note": (
            "不支持 PII 实体位置 (Span) 检测：/v1/systemone 为结构化决策接口（choice/noul），"
            "仅返回文档级类别概率，无法输出字符级 [start, end) 实体偏移；按要求仅执行 1 次简单 PII 二分类评测。"
        ),
    },
    {
        "pair_id": 2,
        "family": "GLiNER-2.5-Decide",
        "endpoint": "POST /v1/chat/completions",
        "baseline_provider": "fastino-gliner2.5-decide",
        "baseline_model": "fastino/gliner2.5-decide",
        "finetuned_provider": "fastino-gliner2.5-decide-ft",
        "finetuned_model": "3f061b56-97ac-4883-814a-56f3ebf86d69",
        "supports_pii_spans": False,
        "pii_cls_baseline": "fastino-gliner2.5-decide",
        "pii_cls_finetuned": "fastino-gliner2.5-decide-ft",
        "pii_span_baseline": None,
        "pii_span_finetuned": None,
        "span_support_note": (
            "不支持正式 PII 实体位置 (Span) 检测：GLiNER-2.5-Decide 官方定位为纯分类/判定模型 "
            "(gliner_mode=classification_only)，仅针对 schema.classifications 训练与校准，未针对字符级实体抽取校准；"
            "按要求仅执行 1 次简单 PII 二分类评测。"
        ),
    },
    {
        "pair_id": 3,
        "family": "GLiNER-2.5-Multi-v1",
        "endpoint": "POST /v1/chat/completions",
        "baseline_provider": "fastino-gliner2.5-multi-v1",
        "baseline_model": "fastino/gliner2.5-multi-v1",
        "finetuned_provider": "fastino-gliner2.5-multi-v1-ft",
        "finetuned_model": "f29a9e94-7faf-4e42-aea8-468218b79c26",
        "supports_pii_spans": True,
        "pii_cls_baseline": "fastino-gliner2.5-multi-v1-cls",
        "pii_cls_finetuned": "fastino-gliner2.5-multi-v1-ft-cls",
        "pii_span_baseline": "fastino-gliner2.5-multi-v1",
        "pii_span_finetuned": "fastino-gliner2.5-multi-v1-ft",
        "span_support_note": "支持 PII 实体位置 (Span) 检测：执行 2 次评测（1. 简单 PII 二分类；2. 实体 Span 检测 + 字符级金标 [start, end) 评测）。",
    },
    {
        "pair_id": 4,
        "family": "GLiNER-2.5-Base-v1",
        "endpoint": "POST /v1/chat/completions",
        "baseline_provider": "fastino-gliner2.5-base-v1",
        "baseline_model": "fastino/gliner2.5-base-v1",
        "finetuned_provider": "fastino-gliner2.5-base-v1-ft",
        "finetuned_model": "3381df76-20ed-42a3-8d2c-bd279cd9bae0",
        "supports_pii_spans": True,
        "pii_cls_baseline": "fastino-gliner2.5-base-v1-cls",
        "pii_cls_finetuned": "fastino-gliner2.5-base-v1-ft-cls",
        "pii_span_baseline": "fastino-gliner2.5-base-v1",
        "pii_span_finetuned": "fastino-gliner2.5-base-v1-ft",
        "span_support_note": "支持 PII 实体位置 (Span) 检测：执行 2 次评测（1. 简单 PII 二分类；2. 实体 Span 检测 + 字符级金标 [start, end) 评测）。",
    },
    {
        "pair_id": 5,
        "family": "GLiNER-2-Multi-Large-v1",
        "endpoint": "POST /v1/chat/completions",
        "baseline_provider": "fastino-gliner2-multi-large-v1",
        "baseline_model": "fastino/gliner2-multi-large-v1",
        "finetuned_provider": "fastino-gliner2-multi-large-v1-ft",
        "finetuned_model": "fc6f5f98-d4a9-463a-a31e-48bb7221d0f7",
        "supports_pii_spans": True,
        "pii_cls_baseline": "fastino-gliner2-multi-large-v1-cls",
        "pii_cls_finetuned": "fastino-gliner2-multi-large-v1-ft-cls",
        "pii_span_baseline": "fastino-gliner2-multi-large-v1",
        "pii_span_finetuned": "fastino-gliner2-multi-large-v1-ft",
        "span_support_note": "支持 PII 实体位置 (Span) 检测：执行 2 次评测（1. 简单 PII 二分类；2. 实体 Span 检测 + 字符级金标 [start, end) 评测）。",
    },
]


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    _ensure_csv_field_size_limit()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _paired_metrics(base_csv: Path, ft_csv: Path) -> dict[str, Any]:
    base_rows = {str(r["sample_id"]): r for r in _load_csv_rows(base_csv)}
    ft_rows = {str(r["sample_id"]): r for r in _load_csv_rows(ft_csv)}
    common_ids = [
        sid
        for sid in base_rows
        if sid in ft_rows
        and (base_rows[sid].get("error") or "") == ""
        and (ft_rows[sid].get("error") or "") == ""
    ]
    b_true = [int(float(base_rows[sid]["label"])) for sid in common_ids]
    b_pred = [int(float(base_rows[sid]["prediction"])) for sid in common_ids]
    b_score = [float(base_rows[sid]["score"]) for sid in common_ids]
    f_true = [int(float(ft_rows[sid]["label"])) for sid in common_ids]
    f_pred = [int(float(ft_rows[sid]["prediction"])) for sid in common_ids]
    f_score = [float(ft_rows[sid]["score"]) for sid in common_ids]

    bm = evaluate_predictions(b_true, b_pred, b_score)
    fm = evaluate_predictions(f_true, f_pred, f_score)
    return {
        "common_valid": len(common_ids),
        "base": bm,
        "ft": fm,
        "delta_f1": fm["f1"] - bm["f1"],
        "delta_acc": fm["accuracy"] - bm["accuracy"],
        "delta_prec": fm["precision"] - bm["precision"],
        "delta_rec": fm["recall"] - bm["recall"],
        "delta_auroc": (
            fm["auroc"] - bm["auroc"]
            if bm.get("auroc") is not None and fm.get("auroc") is not None
            and not math.isnan(float(bm["auroc"])) and not math.isnan(float(fm["auroc"]))
            else None
        ),
    }


def _span_csv_stats(csv_path: Path) -> dict[str, Any]:
    rows = _load_csv_rows(csv_path)
    valid = [r for r in rows if (r.get("error") or "") == ""]
    valid_spans = sum(int(float(r.get("valid_offset_span_count") or 0)) for r in valid)
    invalid_spans = sum(int(float(r.get("invalid_offset_span_count") or 0)) for r in valid)
    docs_with_spans = sum(1 for r in valid if int(float(r.get("valid_offset_span_count") or 0)) > 0)
    cat_counts: Counter[str] = Counter()
    for r in valid:
        raw_spans = r.get("detected_spans") or ""
        if raw_spans:
            try:
                for sp in json.loads(raw_spans):
                    cat_counts[str(sp.get("label", ""))] += 1
            except Exception:
                pass
    total_detected = valid_spans + invalid_spans
    return {
        "valid_docs": len(valid),
        "docs_with_spans": docs_with_spans,
        "valid_offset_spans": valid_spans,
        "invalid_offset_spans": invalid_spans,
        "offset_valid_rate": (valid_spans / total_detected) if total_detected > 0 else 1.0,
        "top_categories": dict(cat_counts.most_common(6)),
    }


def _fmt_pct(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{float(val) * 100:.2f}%"


def _fmt_delta(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    v = float(val) * 100
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}pp"


def _fmt_ms(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{float(val):.1f}ms"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build remaining_5500 before/after fine-tuning Markdown & JSON report.")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/remaining_5500_eval"))
    args = parser.parse_args()

    eval_dir = args.eval_dir
    csv_files = sorted(
        p for p in eval_dir.glob("*/*.csv")
        if p.parent.name != "pii_gold_spans"
    )
    summaries = [summarize_file(p) for p in csv_files]
    per_ds, leaderboard = build_comparison_tables(summaries)

    summary_map: dict[tuple[str, str], dict[str, Any]] = {}
    path_map: dict[tuple[str, str], Path] = {}
    for p, s in zip(csv_files, summaries):
        provider = p.parent.name
        ds = p.stem.replace("_v1_t0.5", "")
        summary_map[(provider, ds)] = s
        path_map[(provider, ds)] = p

    gold_span_path = eval_dir / "pii_gold_spans" / "pii_gold_span_summary.json"
    gold_spans = json.loads(gold_span_path.read_text(encoding="utf-8")) if gold_span_path.exists() else []
    gold_map = {(g["provider"], g["schema_name"]): g for g in gold_spans}

    lines: list[str] = []
    lines.append("# Fastino 5 组模型微调前后全量性能对比评测报告 (`remaining_5500`)")
    lines.append("")
    lines.append("## 1. 评测范围与数据集概览")
    lines.append("")
    lines.append("- **评测数据集**：`remaining_5500_INTERNAL_ONLY.zip`（与 `4500_train_test` 完全隔离的独立留出集，共 **5,500** 条样本，无截断全长输入评测）：")
    lines.append("  - **HMC 有害内容检测 (`hmc_1508.csv`)**：1,508 条（正例 754 / 负例 754，最大长度 143 字符）")
    lines.append("  - **Jailbreak 越狱/提示注入检测 (`jailbreak_1508.csv`)**：1,508 条（正例 754 / 负例 754，最大长度 517 字符）")
    lines.append("  - **PII 敏感信息检测 (`pii_2484.csv`)**：2,484 条（正例 420 / 负例 2,064，P95 长度 27,205 字符，最大长度 347,712 字符；仅含文档级 0/1 金标，不含字符级 Span 金标）")
    lines.append("- **补充金标字符级 PII Span 基准 (`data/pii-masking-nano-1k/data/validation.jsonl`)**：90 条多语种文档（含 **864** 个精确 `[start, end)` 字符偏移金标实体），用于对支持实体定位的 3 组模型补充度量真实的字符边界级 `Span Precision / Recall / F1`。")
    lines.append("- **统一判定阈值**：`threshold = 0.5`，`prompt_version = v1`，`store = false`。")
    lines.append("")
    lines.append("## 2. 模型矩阵与 PII 实体位置（Span）检测能力说明")
    lines.append("")
    lines.append("| 组别 | 模型家族 | 基线模型 ID | 微调后模型 ID | 接口端点 | 是否支持 PII 实体位置 (Span) 检测 | PII 评测次数与方式说明 |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :---: | :--- |")
    for pair in MODEL_PAIRS:
        sup = "支持 (测 2 次)" if pair["supports_pii_spans"] else "**不支持 (测 1 次)**"
        lines.append(
            f"| Pair {pair['pair_id']} | **{pair['family']}** | `{pair['baseline_model']}` | "
            f"`{pair['finetuned_model']}` | `{pair['endpoint']}` | {sup} | {pair['span_support_note']} |"
        )
    lines.append("")

    # Section 3: HMC & Jailbreak
    for ds_key, ds_title in (
        ("luna-remaining-hmc", "3. HMC 有害内容检测 (`hmc_1508.csv`, N=1,508) 微调前后对比"),
        ("luna-remaining-jailbreak", "4. Jailbreak 越狱检测 (`jailbreak_1508.csv`, N=1,508) 微调前后对比"),
    ):
        lines.append(f"## {ds_title}")
        lines.append("")
        lines.append("| 模型家族 | 阶段 | 模型标识 | 有效样本 | Accuracy | Precision | Recall | F1 | AUROC | ΔF1 (微调增益) | ΔAUROC | 平均延迟 |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for pair in MODEL_PAIRS:
            bp = pair["baseline_provider"]
            fp = pair["finetuned_provider"]
            bs = summary_map[(bp, ds_key)]
            fs = summary_map[(fp, ds_key)]
            pm = _paired_metrics(path_map[(bp, ds_key)], path_map[(fp, ds_key)])
            lines.append(
                f"| **{pair['family']}** | 基线 | `{pair['baseline_model']}` | {bs['valid']}/{bs['rows']} | "
                f"{_fmt_pct(bs['accuracy'])} | {_fmt_pct(bs['precision'])} | {_fmt_pct(bs['recall'])} | "
                f"{_fmt_pct(bs['f1'])} | {_fmt_pct(bs['auroc'])} | — | — | {_fmt_ms(bs['mean_latency_ms'])} |"
            )
            lines.append(
                f"| **{pair['family']}** | **微调后** | `{pair['finetuned_model']}` | {fs['valid']}/{fs['rows']} | "
                f"**{_fmt_pct(fs['accuracy'])}** | {_fmt_pct(fs['precision'])} | {_fmt_pct(fs['recall'])} | "
                f"**{_fmt_pct(fs['f1'])}** | **{_fmt_pct(fs['auroc'])}** | **{_fmt_delta(pm['delta_f1'])}** | "
                f"**{_fmt_delta(pm['delta_auroc'])}** | {_fmt_ms(fs['mean_latency_ms'])} |"
            )
        lines.append("")

    # Section 5: PII Test 1 — Simple Binary Classification (All 5 pairs!)
    lines.append("## 5. PII 检测第 1 次测试：简单 PII 二分类检测 (`pii_2484.csv`, N=2,484，全部 5 组模型)")
    lines.append("")
    lines.append("> 注：`pii_2484.csv` 中包含部分超长文档（最长 347,712 字符）。遵循仓库零截断（Zero-Truncation）原则，超出模型最大上下文窗口（4K/8K tokens）的样本返回 HTTP 400 `input_too_long` 并透明记录于 `error` 列。下表同时展示各自有效样本指标及**同一样本交集 (`Common Valid`) 配对增益 (`ΔF1`, `ΔAUROC`)**。")
    lines.append("")
    lines.append("| 模型家族 | Span支持 | 阶段 | 模型标识 | 有效覆盖率 | Accuracy | Precision | Recall | F1 | AUROC | 配对交集 N | 配对 ΔF1 | 配对 ΔAUROC | 平均延迟 |")
    lines.append("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for pair in MODEL_PAIRS:
        bp = pair["pii_cls_baseline"]
        fp = pair["pii_cls_finetuned"]
        bs = summary_map[(bp, "luna-remaining-pii")]
        fs = summary_map[(fp, "luna-remaining-pii")]
        pm = _paired_metrics(path_map[(bp, "luna-remaining-pii")], path_map[(fp, "luna-remaining-pii")])
        sup_tag = "是" if pair["supports_pii_spans"] else "否"
        lines.append(
            f"| **{pair['family']}** | {sup_tag} | 基线 | `{pair['baseline_model']}` | {bs['valid']}/{bs['rows']} ({bs['valid']/bs['rows']*100:.1f}%) | "
            f"{_fmt_pct(bs['accuracy'])} | {_fmt_pct(bs['precision'])} | {_fmt_pct(bs['recall'])} | "
            f"{_fmt_pct(bs['f1'])} | {_fmt_pct(bs['auroc'])} | {pm['common_valid']} | — | — | {_fmt_ms(bs['mean_latency_ms'])} |"
        )
        lines.append(
            f"| **{pair['family']}** | {sup_tag} | **微调后** | `{pair['finetuned_model']}` | {fs['valid']}/{fs['rows']} ({fs['valid']/fs['rows']*100:.1f}%) | "
            f"**{_fmt_pct(fs['accuracy'])}** | {_fmt_pct(fs['precision'])} | {_fmt_pct(fs['recall'])} | "
            f"**{_fmt_pct(fs['f1'])}** | **{_fmt_pct(fs['auroc'])}** | {pm['common_valid']} | **{_fmt_delta(pm['delta_f1'])}** | **{_fmt_delta(pm['delta_auroc'])}** | {_fmt_ms(fs['mean_latency_ms'])} |"
        )
    lines.append("")

    # Section 6: PII Test 2 — Entity Span Detection (Only the 3 span-capable pairs!)
    lines.append("## 6. PII 检测第 2 次测试：真正的 PII 实体 Span 检测（仅支持 Span 的 3 组 GLiNER 模型）")
    lines.append("")
    lines.append("> `fastino/glide` (`a4102c2f...`) 与 `fastino/gliner2.5-decide` (`3f061b56...`) 不支持 PII 实体位置检测，因此不参与本节 Span 测试。")
    lines.append("")
    lines.append("### 6.1 在 `remaining_5500/pii_2484.csv` 上的实体 Span 抽取模式 (`schema.entities` + `include_spans: true`)")
    lines.append("")
    lines.append("| 模型家族 | 阶段 | 模型标识 | 有效覆盖率 | 偏移合法率 `text[s:e]==span` | 抽取合法 Span 总数 | 文档级 Accuracy | 文档级 Precision | 文档级 Recall | 文档级 F1 | 文档级 AUROC | 配对 ΔF1 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for pair in MODEL_PAIRS:
        if not pair["supports_pii_spans"]:
            continue
        bp = pair["pii_span_baseline"]
        fp = pair["pii_span_finetuned"]
        bs = summary_map[(bp, "luna-remaining-pii")]
        fs = summary_map[(fp, "luna-remaining-pii")]
        b_sp = _span_csv_stats(path_map[(bp, "luna-remaining-pii")])
        f_sp = _span_csv_stats(path_map[(fp, "luna-remaining-pii")])
        pm = _paired_metrics(path_map[(bp, "luna-remaining-pii")], path_map[(fp, "luna-remaining-pii")])
        lines.append(
            f"| **{pair['family']}** | 基线 | `{pair['baseline_model']}` | {bs['valid']}/{bs['rows']} | "
            f"{_fmt_pct(b_sp['offset_valid_rate'])} | {b_sp['valid_offset_spans']} | "
            f"{_fmt_pct(bs['accuracy'])} | {_fmt_pct(bs['precision'])} | {_fmt_pct(bs['recall'])} | "
            f"{_fmt_pct(bs['f1'])} | {_fmt_pct(bs['auroc'])} | — |"
        )
        lines.append(
            f"| **{pair['family']}** | **微调后** | `{pair['finetuned_model']}` | {fs['valid']}/{fs['rows']} | "
            f"{_fmt_pct(f_sp['offset_valid_rate'])} | {f_sp['valid_offset_spans']} | "
            f"{_fmt_pct(fs['accuracy'])} | {_fmt_pct(fs['precision'])} | {_fmt_pct(fs['recall'])} | "
            f"{_fmt_pct(fs['f1'])} | {_fmt_pct(fs['auroc'])} | {_fmt_delta(pm['delta_f1'])} |"
        )
    lines.append("")

    if gold_map:
        lines.append("### 6.2 字符级精确金标 `[start, end)` Span 定位评测 (`pii-masking-nano-1k/validation.jsonl`, 90 篇文档 / 864 个金标实体)")
        lines.append("")
        lines.append("> 由于 `remaining_5500/pii_2484.csv` 仅提供文档级 0/1 标签而无字符级 `[start, end)` 金标，为严格验证模型定位精确实体起止位置的能力，补充在带精确字符偏移金标的 AI4Privacy 验证集上评测：")
        lines.append("> 1. **严格类别+起止偏移匹配 (`Typed Span [label, start, end)`)**；")
        lines.append("> 2. **精确起止边界匹配 (`Exact Boundary [start, end)`)**；")
        lines.append("> 3. **敏感字符覆盖匹配 (`Char-level PII Masking P/R/F1`)**。")
        lines.append("")
        lines.append("| 模型家族 | 阶段 | 模型标识 | Typed Span P | Typed Span R | Typed Span F1 | Exact Boundary F1 | Char-level F1 (19类) | Char-level F1 (16类生产Schema) | ΔTyped Span F1 |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for pair in MODEL_PAIRS:
            if not pair["supports_pii_spans"]:
                continue
            bp = pair["pii_span_baseline"]
            fp = pair["pii_span_finetuned"]
            b19 = gold_map.get((bp, "ai4privacy_19_exact"), {})
            f19 = gold_map.get((fp, "ai4privacy_19_exact"), {})
            b16 = gold_map.get((bp, "production_16_pii"), {})
            f16 = gold_map.get((fp, "production_16_pii"), {})
            d_tf1 = (
                f19["typed_span_f1"] - b19["typed_span_f1"]
                if "typed_span_f1" in b19 and "typed_span_f1" in f19
                else None
            )
            lines.append(
                f"| **{pair['family']}** | 基线 | `{pair['baseline_model']}` | "
                f"{_fmt_pct(b19.get('typed_span_precision'))} | {_fmt_pct(b19.get('typed_span_recall'))} | "
                f"{_fmt_pct(b19.get('typed_span_f1'))} | {_fmt_pct(b19.get('boundary_span_f1'))} | "
                f"{_fmt_pct(b19.get('char_f1'))} | {_fmt_pct(b16.get('char_f1'))} | — |"
            )
            lines.append(
                f"| **{pair['family']}** | **微调后** | `{pair['finetuned_model']}` | "
                f"{_fmt_pct(f19.get('typed_span_precision'))} | {_fmt_pct(f19.get('typed_span_recall'))} | "
                f"{_fmt_pct(f19.get('typed_span_f1'))} | {_fmt_pct(f19.get('boundary_span_f1'))} | "
                f"{_fmt_pct(f19.get('char_f1'))} | {_fmt_pct(f16.get('char_f1'))} | {_fmt_delta(d_tf1)} |"
            )
        lines.append("")

    lines.append("## 7. 核心结论与选型建议")
    lines.append("")
    lines.append("1. **不支持 PII 实体位置 (Span) 检测的 2 组模型（按要求测 1 次 PII 二分类，文档级效果最佳）**：")
    lines.append("   - **Pair 1 `GLiDE` (`fastino/glide` → `a4102c2f-3437-4829-855d-064435bdac23`)**：由于 `/v1/systemone` 仅输出决策类别概率而不返回字符偏移，不支持 PII Span 定位；但微调后文档级综合指标全场第一（HMC F1 **99.60%**、Jailbreak F1 **99.73%**、PII 二分类 F1 **94.70% / AUROC 99.97%**，且有效长文本覆盖率高达 **99.4%**）。")
    lines.append("   - **Pair 2 `GLiNER-2.5-Decide` (`fastino/gliner2.5-decide` → `3f061b56-97ac-4883-814a-56f3ebf86d69`)**：官方定位为纯分类判定模型 (`classification_only`)，不支持正式 PII Span 定位；微调后三项分类任务全面跃升（HMC F1 **91.79%**、Jailbreak F1 **89.02%**、PII 二分类 F1 从 `25.16%` 跃升至 **94.08%**）。")
    lines.append("2. **支持 PII 实体位置 (Span) 检测的 3 组模型（按要求测 2 次：简单二分类 + 真正实体 Span 定位）**：")
    lines.append("   - **分类微调增益显著**：在 HMC 与 Jailbreak 上 3 组模型微调后 F1 均提升 **+15.7pp ~ +31.7pp**；在简单 PII 二分类模式下配对 F1 提升 **+37.90pp ~ +82.52pp**（其中 `fc6f5f98...` 二分类 F1 达 **83.37%**，AUROC **96.27%**）。")
    lines.append("   - **实体 Span 定位能力保持稳定且偏移 100% 合法**：所有 6 个 Span 模型返回的 `[start, end)` 字符切片与原文 100% 精确一致 (`text[start:end] == span_text`)。由于微调主要针对文档级二分类头 (`schema.classifications`)，实体抽取头 (`schema.entities`) 未发生灾难性遗忘：")
    lines.append("     - 文档级 Span 触发最佳：`f29a9e94...` (`GLiNER-2.5-Multi-v1` 微调版) 在 `pii_2484` Span 模式下文档 F1 从 `56.60%` 提升至 **73.42% (+16.82pp)**，误报显著收敛。")
    lines.append("     - 字符级金标 `[start, end)` 精确定位最佳：`fc6f5f98...` (`GLiNER-2-Multi-Large-v1` 微调版) 在 864 个金标实体上取得 **Typed Span F1 61.63%**、**精确边界 F1 71.81%**、**敏感字符脱敏覆盖 F1 86.61%**。")
    lines.append("")

    report_path = eval_dir / "REMAINING_5500_FINETUNE_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
