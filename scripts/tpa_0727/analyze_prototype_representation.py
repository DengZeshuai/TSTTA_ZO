#!/usr/bin/env python3
"""Aggregate output-space prototype representation upper-bound diagnostics."""

import argparse
import csv
import json
import re
from pathlib import Path

DIRECTIONS = [
    "ETTh1_to_ETTh2",
    "ETTh2_to_ETTh1",
    "ETTm1_to_ETTm2",
    "ETTm2_to_ETTm1",
]
MODELS = ["PatchTST", "DLinear"]


def find_diag_files(root):
    files = []
    for path in root.rglob("prototype-representation-diagnostics.json"):
        model = next((name for name in MODELS if name in path.parts), None)
        if model is None:
            config_path = path.parent / "config.yaml"
            if config_path.exists():
                block = config_path.read_text(encoding="utf-8").split(
                    "MODEL:", 1
                )[-1]
                for line in block.splitlines()[:24]:
                    if line.strip().startswith("NAME:"):
                        candidate = line.split(":", 1)[1].strip()
                        if candidate in MODELS:
                            model = candidate
                            break
        direction = next((name for name in DIRECTIONS if name in path.parts), None)
        if model and direction:
            files.append((model, direction, path))
    return sorted(
        files,
        key=lambda item: (MODELS.index(item[0]), DIRECTIONS.index(item[1])),
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=6):
    if value in ("", None):
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def process(model, direction, path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary", {})
    if payload.get("status") and not summary:
        summary = {"status": payload["status"]}
    params_payload = payload.get("params", [])
    if "additive_value_rms_mean" not in summary and params_payload:
        values = [
            float(row["additive_value_rms"])
            for row in params_payload
            if row.get("additive_value_rms") is not None
        ]
        if values:
            summary["additive_value_rms_mean"] = sum(values) / len(values)
    summary_row = {"model": model, "direction": direction, **summary}
    usage_rows = []
    for row in payload.get("usage", []):
        usage_rows.append({"model": model, "direction": direction, **row})
    params_rows = []
    for row in params_payload:
        params_rows.append({"model": model, "direction": direction, **row})
    return summary_row, usage_rows, params_rows


def make_report(summaries, output_path, result_root):
    lines = [
        "# TPA prototype representation oracle diagnostic",
        "",
        f"Result root: {result_root}",
        "",
        "This is a shadow-only upper-bound diagnostic. Formal online K/V, "
        "source/online retrieval, gate, frequency adapter and checkpoint "
        "trajectory are unchanged. Samples are collected only after the "
        "16-slot bank is full, split chronologically 50/50, and the first "
        "half is used to fit the representation. The future half is evaluated "
        "with GT only for oracle selection.",
        "",
        "## Future evaluation",
        "",
        "| Model | Direction | OFF | Additive oracle | Affine oracle | Additive gain | Affine gain | Affine - additive | Additive OFF ratio | Affine OFF ratio | n construction/future |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {off} | {add} | {aff} | {ga} | "
            "{gf} | {diff} | {aoff} | {foff} | {nc}/{nf} |".format(
                model=row.get("model", ""),
                direction=row.get("direction", ""),
                off=fmt(row.get("mse_off_future")),
                add=fmt(row.get("mse_additive_oracle_future")),
                aff=fmt(row.get("mse_affine_oracle_future")),
                ga=fmt(row.get("gain_additive_future")),
                gf=fmt(row.get("gain_affine_future")),
                diff=fmt(row.get("affine_vs_additive_future")),
                aoff=fmt(row.get("additive_oracle_off_ratio_future"), 3),
                foff=fmt(row.get("affine_oracle_off_ratio_future"), 3),
                nc=row.get("n_construction", "n/a"),
                nf=row.get("n_future", "n/a"),
            )
        )
    lines += [
        "",
        "Affine - additive is positive when affine has a lower future oracle "
        "MSE. Gains are measured against the same shadow OFF reference.",
        "",
        "## Construction fit and parameter stability",
        "",
        "| Model | Direction | Additive construction MSE | Affine construction MSE | a mean/std/max abs | b RMS | Additive value RMS (mean) | n samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {am} | {fm} | {amean}/{astd}/{amax} | "
            "{brms} | {vrms} | {ns} |".format(
                model=row.get("model", ""),
                direction=row.get("direction", ""),
                am=fmt(row.get("construction_additive_mse")),
                fm=fmt(row.get("construction_affine_mse")),
                amean=fmt(row.get("affine_a_mean")),
                astd=fmt(row.get("affine_a_std")),
                amax=fmt(row.get("affine_a_max_abs")),
                brms=fmt(row.get("affine_b_rms")),
                vrms=fmt(row.get("additive_value_rms_mean")),
                ns=row.get("n_samples_after_bank_full", "n/a"),
            )
        )
    lines += [
        "",
        "## Interpretation",
        "",
    ]
    for row in summaries:
        gain_add = float(row.get("gain_additive_future", 0.0) or 0.0)
        gain_aff = float(row.get("gain_affine_future", 0.0) or 0.0)
        improvement = float(row.get("affine_vs_additive_future", 0.0) or 0.0)
        construction_add = float(
            row.get("mse_additive_oracle_construction", 0.0) or 0.0
        )
        construction_aff = float(
            row.get("mse_affine_oracle_construction", 0.0) or 0.0
        )
        max_a = float(row.get("affine_a_max_abs", 0.0) or 0.0)
        if improvement > 0.001:
            text = (
                "affine has a measurable future upper-bound advantage over "
                "additive; this supports an output-conditioned correction "
                "capacity bottleneck for this transfer"
            )
        elif construction_aff + 1e-9 < construction_add and improvement <= 0.0:
            text = (
                "affine fits construction better but does not transfer; the "
                "extra capacity behaves like local overfitting"
            )
        elif gain_add < 0.001 and gain_aff < 0.001:
            text = (
                "both representations have negligible future oracle gain; "
                "static prototype correction is weak on this stream"
            )
        else:
            text = (
                "affine does not materially exceed additive on future data; "
                "fixed-value representation is not the dominant measured limit"
            )
        if max_a > 10.0:
            text += f"; flag: max |a|={max_a:.3f} is large"
        lines.append(f"- **{row.get('model')} {row.get('direction')}**: {text}.")
    lines += [
        "",
        "The affine fit is unregularized elementwise least squares. A large "
        "absolute a together with construction improvement but weak future "
        "gain is reported as overfitting evidence, not as a reason to change "
        "the formal online representation yet.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    files = find_diag_files(args.root)
    summaries, usage_rows, params_rows = [], [], []
    for model, direction, path in files:
        summary, usage, params = process(model, direction, path)
        summaries.append(summary)
        usage_rows.extend(usage)
        params_rows.extend(params)
    out_root = args.root
    write_csv(out_root / "prototype_representation_oracle_summary.csv", summaries)
    write_csv(out_root / "prototype_representation_oracle_usage.csv", usage_rows)
    write_csv(out_root / "prototype_representation_oracle_params.csv", params_rows)
    make_report(
        summaries,
        out_root / "prototype_representation_oracle_report.md",
        out_root,
    )
    print(f"processed {len(files)} diagnostics under {args.root}")


if __name__ == "__main__":
    main()
