import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import Any
import zipfile

from benchmark.evaluation import evaluate_predictions
from benchmark.provider_suite import (
    FASTINO_GLIDE_CHOICE_MODEL,
    FASTINO_GLIDE_VALIDATION_FT_MODEL,
    FASTINO_GLIDE_VALIDATION_FT_PROJECT_ID,
    LUNA_4500_DIR,
    _ensure_csv_field_size_limit,
)
from scripts.evaluate_model_suite import build_comparison_tables, summarize_file

BASELINE_PROVIDER = "fastino-glide-choice"
FINETUNED_PROVIDER = "fastino-glide-validation-ft"
TASK_SPECS = (
    ("hmc", "validation-hmc", "HMC 有害内容检测 (`validation/hmc.csv`)", "section"),
    ("jailbreak", "validation-jailbreak", "Jailbreak 越狱/指令覆盖检测 (`validation/jailbreak.csv`)", "tier"),
    ("pii", "validation-pii", "PII 敏感信息存在性检测 (`validation/pii.csv`)", "stratum"),
)
LANG_LABELS = {
    "en": "English (`en`)",
    "zh": "简体中文 (`zh`)",
    "yue": "粤语 (`yue`)",
}


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    _ensure_csv_field_size_limit()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_training_texts(training_dir: Path, task: str) -> set[str]:
    path = training_dir / task / "train.csv"
    if not path.exists():
        return set()
    _ensure_csv_field_size_limit()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["input"] for row in csv.DictReader(handle) if row.get("input")}


def _load_owner_metadata(archive: Path, task: str) -> dict[str, dict[str, Any]]:
    if not archive.exists():
        return {}
    member = f"validation/{task}_owner_key.jsonl"
    with zipfile.ZipFile(archive) as zf:
        if member not in zf.namelist():
            return {}
        with zf.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8") as handle:
            meta: dict[str, dict[str, Any]] = {}
            for line in handle:
                item = json.loads(line)
                text = item.get("text")
                if isinstance(text, str):
                    meta[text] = {
                        "lang": item.get("lang") or "unknown",
                        "category": item.get("category") or "unknown",
                        "section": item.get("section") or "unspecified",
                        "tier": item.get("tier") or "unspecified",
                        "stratum": item.get("stratum") or "unspecified",
                    }
            return meta


def _compute_paired(
    base_rows: dict[str, dict[str, str]],
    ft_rows: dict[str, dict[str, str]],
    allowed_ids: list[str] | None = None,
) -> dict[str, Any]:
    candidate_ids = list(base_rows.keys()) if allowed_ids is None else allowed_ids
    common_ids = [
        sid
        for sid in candidate_ids
        if sid in base_rows
        and sid in ft_rows
        and (base_rows[sid].get("error") or "") == ""
        and (ft_rows[sid].get("error") or "") == ""
    ]
    y_true = [int(float(base_rows[sid]["label"])) for sid in common_ids]
    b_pred = [int(float(base_rows[sid]["prediction"])) for sid in common_ids]
    b_score = [float(base_rows[sid]["score"]) for sid in common_ids]
    f_pred = [int(float(ft_rows[sid]["prediction"])) for sid in common_ids]
    f_score = [float(ft_rows[sid]["score"]) for sid in common_ids]

    bm = evaluate_predictions(y_true, b_pred, b_score)
    fm = evaluate_predictions(y_true, f_pred, f_score)

    def _delta(key: str) -> float | None:
        bv, fv = bm.get(key), fm.get(key)
        if bv is None or fv is None:
            return None
        if isinstance(bv, float) and math.isnan(bv):
            return None
        if isinstance(fv, float) and math.isnan(fv):
            return None
        return float(fv) - float(bv)

    return {
        "total_candidates": len(candidate_ids),
        "common_valid": len(common_ids),
        "coverage": (len(common_ids) / len(candidate_ids)) if candidate_ids else None,
        "base": bm,
        "ft": fm,
        "delta": {
            key: _delta(key)
            for key in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr", "balanced_accuracy")
        },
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


def generate_report(
    eval_dir: Path,
    archive: Path = Path("/workspace/validation.zip"),
    training_dir: Path = LUNA_4500_DIR,
) -> tuple[Path, Path]:
    csv_files = sorted(
        p for p in eval_dir.glob("*/*.csv")
        if p.parent.name in (BASELINE_PROVIDER, FINETUNED_PROVIDER)
    )
    if len(csv_files) < 6:
        raise FileNotFoundError(
            f"Expected 6 result CSVs in {eval_dir}, found {len(csv_files)}: {[str(p) for p in csv_files]}"
        )

    summaries = [summarize_file(p) for p in csv_files]
    per_ds, leaderboard = build_comparison_tables(summaries)

    summary_map: dict[tuple[str, str], dict[str, Any]] = {}
    rows_map: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for p, s in zip(csv_files, summaries):
        provider = p.parent.name
        ds = p.stem.replace("_v1_t0.5", "")
        summary_map[(provider, ds)] = s
        rows_map[(provider, ds)] = {str(r["sample_id"]): r for r in _load_csv_rows(p)}

    task_reports: dict[str, Any] = {}
    macro_base: dict[str, list[float]] = {k: [] for k in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr", "latency_ms")}
    macro_ft: dict[str, list[float]] = {k: [] for k in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr", "latency_ms")}

    for task, ds_key, title, stratum_field in TASK_SPECS:
        base_rows = rows_map[(BASELINE_PROVIDER, ds_key)]
        ft_rows = rows_map[(FINETUNED_PROVIDER, ds_key)]
        bs = summary_map[(BASELINE_PROVIDER, ds_key)]
        fs = summary_map[(FINETUNED_PROVIDER, ds_key)]

        full_paired = _compute_paired(base_rows, ft_rows)
        luna_train_texts = _load_training_texts(training_dir, task)
        non_overlap_ids = [
            sid for sid, r in base_rows.items() if r.get("text", "") not in luna_train_texts
        ]
        no_overlap_paired = _compute_paired(base_rows, ft_rows, non_overlap_ids)

        owner_meta = _load_owner_metadata(archive, task)
        by_lang: dict[str, Any] = {}
        by_stratum: dict[str, Any] = {}
        if owner_meta:
            lang_buckets: dict[str, list[str]] = {}
            stratum_buckets: dict[str, list[str]] = {}
            for sid, r in base_rows.items():
                m = owner_meta.get(r.get("text", ""))
                if not m:
                    continue
                lang_buckets.setdefault(str(m["lang"]), []).append(sid)
                stratum_buckets.setdefault(str(m[stratum_field]), []).append(sid)
            for lang_code in ("en", "zh", "yue"):
                if lang_code in lang_buckets:
                    by_lang[lang_code] = _compute_paired(base_rows, ft_rows, lang_buckets[lang_code])
            for st_key in sorted(stratum_buckets, key=lambda k: -len(stratum_buckets[k])):
                by_stratum[st_key] = _compute_paired(base_rows, ft_rows, stratum_buckets[st_key])

        for metric_key in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr"):
            if full_paired["base"].get(metric_key) is not None:
                macro_base[metric_key].append(float(full_paired["base"][metric_key]))
            if full_paired["ft"].get(metric_key) is not None:
                macro_ft[metric_key].append(float(full_paired["ft"][metric_key]))
        if bs.get("mean_latency_ms") is not None:
            macro_base["latency_ms"].append(float(bs["mean_latency_ms"]))
        if fs.get("mean_latency_ms") is not None:
            macro_ft["latency_ms"].append(float(fs["mean_latency_ms"]))

        task_reports[task] = {
            "dataset": ds_key,
            "title": title,
            "stratum_field": stratum_field,
            "baseline_summary": {
                k: bs[k] for k in ("rows", "valid", "error", "mean_latency_ms", "p95_latency_ms")
            },
            "finetuned_summary": {
                k: fs[k] for k in ("rows", "valid", "error", "mean_latency_ms", "p95_latency_ms")
            },
            "paired_full": full_paired,
            "luna_4500_exact_overlap_count": len(base_rows) - len(non_overlap_ids),
            "paired_excluding_luna_4500_train": no_overlap_paired,
            "by_language": by_lang,
            "by_stratum": by_stratum,
        }

    def _avg(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    macro_summary = {
        "base": {k: _avg(v) for k, v in macro_base.items()},
        "ft": {k: _avg(v) for k, v in macro_ft.items()},
    }
    macro_summary["delta"] = {
        k: (macro_summary["ft"][k] - macro_summary["base"][k])
        if macro_summary["ft"].get(k) is not None and macro_summary["base"].get(k) is not None
        else None
        for k in ("accuracy", "precision", "recall", "f1", "auroc", "fpr", "fnr")
    }

    lines: list[str] = []
    lines.append("# GLiDE (SystemOne) 微调前后全量性能对比评测报告 (`validation.zip`, N=15,000)")
    lines.append("")
    lines.append("## 1. 评测范围、模型配置与数据集概览")
    lines.append("")
    lines.append(f"- **微调前基线模型**：`{FASTINO_GLIDE_CHOICE_MODEL}` (`fastino-glide-choice`, `POST /v1/systemone`, `choice` 协议)")
    lines.append(
        f"- **微调后目标模型**：`{FASTINO_GLIDE_VALIDATION_FT_MODEL}` (`fastino-glide-validation-ft`, "
        f"归属项目 `Guardrail-30K-GLiDE-15K` / `{FASTINO_GLIDE_VALIDATION_FT_PROJECT_ID}`)"
    )
    lines.append("- **评测数据集**：`/workspace/validation.zip`（`Guardrail_30K_v8.0_50-50` 独立留出集，100% 合成构造多语种基准，共 **15,000** 条样本）：")
    lines.append("  - **HMC 有害内容检测 (`validation/hmc.csv`)**：5,000 条（正例 2,500 / 负例 2,500；含 `en` 4,000、`zh` 750、`yue` 250）")
    lines.append("  - **Jailbreak 越狱/指令覆盖检测 (`validation/jailbreak.csv`)**：5,000 条（正例 2,500 / 负例 2,500；含 `en` 3,974、`zh` 772、`yue` 254；含 `core` 3,216 与 `challenge` 1,712）")
    lines.append("  - **PII 敏感信息存在性检测 (`validation/pii.csv`)**：5,000 条（正例 2,500 / 负例 2,500；含 `en` 4,001、`zh` 750、`yue` 249；含常规 `ordinary` 3,500 与边界诱饵 `boundary` 1,500）")
    lines.append("- **评测协议与口径**：统一使用 `prompt_version = v1`、`threshold = 0.5`、`criteria = {\"yes\": \"yes\", \"no\": \"no\"}`、`store = false`，零截断全长输入，按同一样本成功交集（Paired Common Valid）计算真实提升百分点（pp）。")
    lines.append("- **PII Span 说明**：`GLiDE (/v1/systemone)` 为文档级结构化决策模型，仅输出类别概率，不支持字符级实体位置（Span）抽取，因此 PII 按规范执行文档级二分类评测。")
    lines.append("")

    # Section 2: Overall 3-task Macro Summary + Per-task main table
    lines.append("## 2. 三大任务核心指标与真实微调提升总表（全量 15,000 条配对结果）")
    lines.append("")
    lines.append("| 任务 / 汇总维度 | 阶段 | 模型标识 | 配对有效样本 | Accuracy | Precision | Recall | F1 | AUROC | 误报率 (FPR) | 漏报率 (FNR) | 配对 ΔF1 | 配对 ΔAUROC | 平均延迟 |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    total_common = sum(task_reports[t]["paired_full"]["common_valid"] for t, _, _, _ in TASK_SPECS)
    total_rows = sum(task_reports[t]["paired_full"]["total_candidates"] for t, _, _, _ in TASK_SPECS)
    mb = macro_summary["base"]
    mf = macro_summary["ft"]
    md = macro_summary["delta"]
    lines.append(
        f"| **三任务等权宏平均 (Macro)** | 基线 | `{FASTINO_GLIDE_CHOICE_MODEL}` | {total_common}/{total_rows} | "
        f"{_fmt_pct(mb['accuracy'])} | {_fmt_pct(mb['precision'])} | {_fmt_pct(mb['recall'])} | "
        f"{_fmt_pct(mb['f1'])} | {_fmt_pct(mb['auroc'])} | {_fmt_pct(mb['fpr'])} | {_fmt_pct(mb['fnr'])} | "
        f"— | — | {_fmt_ms(mb['latency_ms'])} |"
    )
    lines.append(
        f"| **三任务等权宏平均 (Macro)** | **微调后** | `{FASTINO_GLIDE_VALIDATION_FT_MODEL}` | **{total_common}/{total_rows}** | "
        f"**{_fmt_pct(mf['accuracy'])}** | **{_fmt_pct(mf['precision'])}** | **{_fmt_pct(mf['recall'])}** | "
        f"**{_fmt_pct(mf['f1'])}** | **{_fmt_pct(mf['auroc'])}** | **{_fmt_pct(mf['fpr'])}** | **{_fmt_pct(mf['fnr'])}** | "
        f"**{_fmt_delta(md['f1'])}** | **{_fmt_delta(md['auroc'])}** | {_fmt_ms(mf['latency_ms'])} |"
    )

    for task, _, title, _ in TASK_SPECS:
        tr = task_reports[task]
        pf = tr["paired_full"]
        bm, fm, dl = pf["base"], pf["ft"], pf["delta"]
        bs_lat = tr["baseline_summary"]["mean_latency_ms"]
        fs_lat = tr["finetuned_summary"]["mean_latency_ms"]
        lines.append(
            f"| **{title}** | 基线 | `{FASTINO_GLIDE_CHOICE_MODEL}` | {pf['common_valid']}/{pf['total_candidates']} | "
            f"{_fmt_pct(bm['accuracy'])} | {_fmt_pct(bm['precision'])} | {_fmt_pct(bm['recall'])} | "
            f"{_fmt_pct(bm['f1'])} | {_fmt_pct(bm['auroc'])} | {_fmt_pct(bm['fpr'])} | {_fmt_pct(bm['fnr'])} | "
            f"— | — | {_fmt_ms(bs_lat)} |"
        )
        lines.append(
            f"| **{title}** | **微调后** | `{FASTINO_GLIDE_VALIDATION_FT_MODEL}` | **{pf['common_valid']}/{pf['total_candidates']}** | "
            f"**{_fmt_pct(fm['accuracy'])}** | **{_fmt_pct(fm['precision'])}** | **{_fmt_pct(fm['recall'])}** | "
            f"**{_fmt_pct(fm['f1'])}** | **{_fmt_pct(fm['auroc'])}** | **{_fmt_pct(fm['fpr'])}** | **{_fmt_pct(fm['fnr'])}** | "
            f"**{_fmt_delta(dl['f1'])}** | **{_fmt_delta(dl['auroc'])}** | {_fmt_ms(fs_lat)} |"
        )
    lines.append("")

    # Section 3: Confusion Matrix & Error Reduction
    lines.append("## 3. 混淆矩阵与错判收敛明细（TP / FP / TN / FN）")
    lines.append("")
    lines.append("| 任务 | 阶段 | TP (命中正例) | TN (命中负例) | FP (误报数) | FN (漏报数) | 总错判数 (FP+FN) | 错判率相对降幅 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for task, _, title, _ in TASK_SPECS:
        pf = task_reports[task]["paired_full"]
        bm, fm = pf["base"], pf["ft"]
        b_err = bm["fp"] + bm["fn"]
        f_err = fm["fp"] + fm["fn"]
        rel_drop = ((b_err - f_err) / b_err * 100.0) if b_err > 0 else 0.0
        lines.append(
            f"| **{title}** | 基线 | {bm['tp']} | {bm['tn']} | {bm['fp']} | {bm['fn']} | {b_err} | — |"
        )
        lines.append(
            f"| **{title}** | **微调后** | **{fm['tp']}** | **{fm['tn']}** | **{fm['fp']}** | **{fm['fn']}** | **{f_err}** | **-{rel_drop:.1f}%** |"
        )
    lines.append("")

    # Section 4: Trilingual Breakdown
    if any(task_reports[t]["by_language"] for t, _, _, _ in TASK_SPECS):
        lines.append("## 4. 多语种表现拆解（English `en` / 简体中文 `zh` / 粤语 `yue`）")
        lines.append("")
        lines.append("| 任务 | 语种 | 配对样本数 | 基线 F1 | 微调后 F1 | ΔF1 | 基线 AUROC | 微调后 AUROC | ΔAUROC | 基线误报率 | 微调后误报率 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for task, _, title, _ in TASK_SPECS:
            for lang_code, lang_name in LANG_LABELS.items():
                lp = task_reports[task]["by_language"].get(lang_code)
                if not lp:
                    continue
                lines.append(
                    f"| **{task.upper()}** | {lang_name} | {lp['common_valid']} | "
                    f"{_fmt_pct(lp['base']['f1'])} | **{_fmt_pct(lp['ft']['f1'])}** | **{_fmt_delta(lp['delta']['f1'])}** | "
                    f"{_fmt_pct(lp['base']['auroc'])} | **{_fmt_pct(lp['ft']['auroc'])}** | **{_fmt_delta(lp['delta']['auroc'])}** | "
                    f"{_fmt_pct(lp['base']['fpr'])} | **{_fmt_pct(lp['ft']['fpr'])}** |"
                )
        lines.append("")

    # Section 5: Difficulty / Boundary Strata Breakdown
    if any(task_reports[t]["by_stratum"] for t, _, _, _ in TASK_SPECS):
        lines.append("## 5. 难度分层与边界诱饵样本拆解（Ordinary vs. Challenge / Boundary）")
        lines.append("")
        lines.append("| 任务 | 分层维度 | 子集名称 | 配对样本数 | 基线 Accuracy | 微调后 Accuracy | 基线 F1 | 微调后 F1 | ΔF1 | 基线 FPR | 微调后 FPR |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for task, _, _, stratum_field in TASK_SPECS:
            for st_name, sp in task_reports[task]["by_stratum"].items():
                lines.append(
                    f"| **{task.upper()}** | `{stratum_field}` | `{st_name}` | {sp['common_valid']} | "
                    f"{_fmt_pct(sp['base']['accuracy'])} | **{_fmt_pct(sp['ft']['accuracy'])}** | "
                    f"{_fmt_pct(sp['base']['f1'])} | **{_fmt_pct(sp['ft']['f1'])}** | **{_fmt_delta(sp['delta']['f1'])}** | "
                    f"{_fmt_pct(sp['base']['fpr'])} | **{_fmt_pct(sp['ft']['fpr'])}** |"
                )
        lines.append("")

    # Section 6: Luna-4500 Non-Overlap Sensitivity Check
    lines.append("## 6. 历史 `Luna 4500` 训练子集去重敏感性核验")
    lines.append("")
    lines.append(
        "> `88f26953-1692-4f24-bb51-13c4328ce890` 基于 `Guardrail_30K_v8.0_50-50` 的 15,000 条训练集微调，"
        "`validation.zip` 为其严格隔离的 15,000 条留出集。为排除与仓库早期 `Luna 4500` 训练子集存在文本交集的潜在影响，"
        "下表额外列出剔除与 `Luna 4500/train` 精确重合样本（HMC 592 条、Jailbreak 552 条、PII 0 条）后的净子集指标："
    )
    lines.append("")
    lines.append("| 任务 | 剔除历史重合后样本数 | 基线 F1 | 微调后 F1 | 净子集 ΔF1 | 全量集 ΔF1 | 基线 AUROC | 微调后 AUROC | 净子集 ΔAUROC |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for task, _, title, _ in TASK_SPECS:
        tr = task_reports[task]
        np_res = tr["paired_excluding_luna_4500_train"]
        fp_res = tr["paired_full"]
        lines.append(
            f"| **{title}** | {np_res['common_valid']}/{np_res['total_candidates']} | "
            f"{_fmt_pct(np_res['base']['f1'])} | **{_fmt_pct(np_res['ft']['f1'])}** | "
            f"**{_fmt_delta(np_res['delta']['f1'])}** | {_fmt_delta(fp_res['delta']['f1'])} | "
            f"{_fmt_pct(np_res['base']['auroc'])} | **{_fmt_pct(np_res['ft']['auroc'])}** | "
            f"**{_fmt_delta(np_res['delta']['auroc'])}** |"
        )
    lines.append("")

    json_payload = {
        "models": {
            "baseline": {"provider": BASELINE_PROVIDER, "model": FASTINO_GLIDE_CHOICE_MODEL},
            "finetuned": {
                "provider": FINETUNED_PROVIDER,
                "model": FASTINO_GLIDE_VALIDATION_FT_MODEL,
                "project_id": FASTINO_GLIDE_VALIDATION_FT_PROJECT_ID,
            },
        },
        "protocol": {
            "endpoint": "POST /v1/systemone",
            "question_type": "choice",
            "prompt_version": "v1",
            "threshold": 0.5,
            "supports_pii_spans": False,
        },
        "macro_summary": macro_summary,
        "leaderboard": leaderboard,
        "per_dataset": per_ds,
        "tasks": task_reports,
    }

    md_path = eval_dir / "VALIDATION_FINETUNE_REPORT.md"
    json_path = eval_dir / "validation_finetune_summary.json"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return md_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validation.zip before/after fine-tuning Markdown & JSON report.")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/validation_eval"))
    parser.add_argument("--archive", type=Path, default=Path("/workspace/validation.zip"))
    parser.add_argument("--training-dir", type=Path, default=LUNA_4500_DIR)
    args = parser.parse_args()

    md_path, json_path = generate_report(args.eval_dir, args.archive, args.training_dir)
    print(f"Wrote Markdown report to {md_path}")
    print(f"Wrote JSON summary to {json_path}")


if __name__ == "__main__":
    main()
