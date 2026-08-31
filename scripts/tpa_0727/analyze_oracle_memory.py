#!/usr/bin/env python3
"""Aggregate sample-level online-memory oracle diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


DIRECTIONS = [
    "ETTh1_to_ETTh2",
    "ETTh2_to_ETTh1",
    "ETTm1_to_ETTm2",
    "ETTm2_to_ETTm1",
]
MODELS = ["PatchTST", "DLinear"]


def finite_corr(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return ""
    x = x[mask]
    y = y[mask]
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return ""
    return float(np.corrcoef(x, y)[0, 1])


def segment_stats(sequence, value, sample_ids):
    positions = [i for i, item in enumerate(sequence) if item == value]
    if not positions:
        return {
            "selected_count": 0,
            "selected_ratio": 0.0,
            "first_selected_step": "",
            "last_selected_step": "",
            "num_segments": 0,
            "max_segment_length": 0,
        }
    segments = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position != previous + 1:
            segments.append((start, previous))
            start = position
        previous = position
    segments.append((start, previous))
    return {
        "selected_count": len(positions),
        "selected_ratio": len(positions) / max(1, len(sequence)),
        "first_selected_step": int(sample_ids[positions[0]]),
        "last_selected_step": int(sample_ids[positions[-1]]),
        "num_segments": len(segments),
        "max_segment_length": max(end - start + 1 for start, end in segments),
    }


def find_diag_files(root):
    files = []
    for path in root.rglob("*-oracle-sample-diagnostics.json"):
        parts = set(path.parts)
        model = next((item for item in MODELS if item in parts), None)
        direction = next((item for item in DIRECTIONS if item in parts), None)
        if model and direction:
            files.append((model, direction, path))
    return sorted(
        files,
        key=lambda item: (MODELS.index(item[0]), DIRECTIONS.index(item[1])),
    )


def load_samples(path):
    payload = json.loads(path.read_text())
    samples = payload.get("samples", payload if isinstance(payload, list) else [])
    return sorted(samples, key=lambda item: int(item["sample_idx"]))


def summarize_group(model, direction, path):
    samples = load_samples(path)
    if not samples:
        raise ValueError(f"no oracle samples in {path}")
    off = np.asarray([float(item["l_off"]) for item in samples])
    current = np.asarray([float(item["l_current"]) for item in samples])
    oracle = np.asarray([float(item["l_oracle"]) for item in samples])
    oracle_ids = np.asarray([int(item["oracle_id"]) for item in samples])
    current_ids = np.asarray([int(item["current_top1_id"]) for item in samples])
    nonoff = oracle_ids > 0
    top1_match = (
        float(np.mean(current_ids[nonoff] == oracle_ids[nonoff]))
        if nonoff.any()
        else ""
    )
    full_bank = np.asarray(
        [int(item.get("online_count", 0)) >= 16 for item in samples],
        dtype=bool,
    )
    full_nonoff = nonoff & full_bank
    oracle_off_ratio_after_full = (
        float(np.mean(oracle_ids[full_bank] == 0))
        if full_bank.any()
        else ""
    )
    top1_match_after_full = (
        float(np.mean(current_ids[full_nonoff] == oracle_ids[full_nonoff]))
        if full_nonoff.any()
        else ""
    )
    similarities = []
    utilities = []
    for item in samples:
        for similarity, loss in zip(
            item.get("candidate_similarities", []),
            item.get("candidate_losses", []),
        ):
            similarities.append(float(similarity))
            utilities.append(float(item["l_off"]) - float(loss))
    oracle_gain = off - oracle
    current_gain = off - current
    positive_oracle = oracle_gain > 1e-12
    summary = {
        "model": model,
        "direction": direction,
        "mse_off": float(off.mean()),
        "mse_current": float(current.mean()),
        "mse_oracle": float(oracle.mean()),
        "delta_current_off": float(current.mean() - off.mean()),
        "gain_oracle": float(oracle_gain.mean()),
        "oracle_headroom": float(current.mean() - oracle.mean()),
        "oracle_off_ratio": float(np.mean(oracle_ids == 0)),
        "oracle_off_ratio_after_full": oracle_off_ratio_after_full,
        "top1_match_after_full": top1_match_after_full,
        "n_full_bank_samples": int(full_bank.sum()),
        "top1_match": top1_match,
        "similarity_utility_corr": finite_corr(similarities, utilities),
        "oracle_gain_median": float(np.median(oracle_gain)),
        "oracle_gain_std": float(np.std(oracle_gain)),
        "oracle_gain_p25": float(np.quantile(oracle_gain, 0.25)),
        "oracle_gain_p75": float(np.quantile(oracle_gain, 0.75)),
        "oracle_positive_ratio": float(np.mean(positive_oracle)),
        "current_gain_mean": float(current_gain.mean()),
        "current_gain_median": float(np.median(current_gain)),
        "current_gain_std": float(np.std(current_gain)),
        "current_gain_p25": float(np.quantile(current_gain, 0.25)),
        "current_gain_p75": float(np.quantile(current_gain, 0.75)),
        "current_positive_ratio": float(np.mean(current_gain > 1e-12)),
        "oracle_positive_current_negative_ratio": (
            float(np.mean(current_gain[positive_oracle] < 0.0))
            if positive_oracle.any()
            else ""
        ),
        "n_samples": int(len(samples)),
    }
    sim_current = []
    sim_oracle = []
    top1_loss_gap = []
    for item in samples:
        if (
            item.get("current_top1_similarity") is not None
            and item.get("oracle_similarity") is not None
        ):
            sim_current.append(float(item["current_top1_similarity"]))
            sim_oracle.append(float(item["oracle_similarity"]))
        top1_loss_gap.append(float(item["l_current_top1"]) - float(item["l_oracle"]))
    if sim_current:
        sim_current = np.asarray(sim_current)
        sim_oracle = np.asarray(sim_oracle)
        summary["current_sim_minus_oracle_sim_mean"] = float(
            np.mean(sim_current - sim_oracle)
        )
        summary["current_sim_ge_oracle_sim_ratio"] = float(
            np.mean(sim_current >= sim_oracle)
        )
    else:
        summary["current_sim_minus_oracle_sim_mean"] = ""
        summary["current_sim_ge_oracle_sim_ratio"] = ""
    summary["current_top1_loss_minus_oracle_loss_mean"] = float(
        np.mean(top1_loss_gap)
    )
    sample_rows = []
    for item in samples:
        sample_rows.append(
            {
                "model": model,
                "direction": direction,
                "sample_idx": int(item["sample_idx"]),
                "online_count": int(item.get("online_count", 0)),
                "L_off": float(item["l_off"]),
                "L_current": float(item["l_current"]),
                "L_oracle": float(item["l_oracle"]),
                "oracle_id": int(item["oracle_id"]),
                "current_top1_id": int(item["current_top1_id"]),
                "current_top1_similarity": item.get("current_top1_similarity"),
                "oracle_similarity": item.get("oracle_similarity"),
                "oracle_gain": float(item["oracle_gain"]),
                "current_gain": float(item["current_gain"]),
                "current_top1_loss": float(item["l_current_top1"]),
            }
        )
    sequence = [int(item["oracle_id"]) for item in samples]
    sample_ids = [int(item["sample_idx"]) for item in samples]
    usage_rows = []
    for prototype_id in range(1, 17):
        usage = segment_stats(sequence, prototype_id, sample_ids)
        usage_rows.append(
            {
                "model": model,
                "direction": direction,
                "prototype_id": prototype_id,
                **usage,
            }
        )
    off_usage = segment_stats(sequence, 0, sample_ids)
    summary["off_num_segments"] = off_usage["num_segments"]
    summary["off_max_segment_length"] = off_usage["max_segment_length"]
    return summary, usage_rows, sample_rows


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value):
    if value == "":
        return "n/a"
    return f"{float(value):.6f}"


def make_report(summaries, usage_rows, output_path, result_root):
    by_key = {(row["model"], row["direction"]): row for row in summaries}
    lines = [
        "# TPA online memory oracle retrieval diagnostic",
        "",
        f"Result root: {result_root}",
        "",
        "This is a shadow-only diagnostic. Formal source/online retrieval, "
        "frequency adapter, gate, online keys and values were not changed. "
        "For each sample, oracle_id=0 means online-off; 1..16 means using "
        "only that single online prototype. The current result remains the "
        "normal separate online soft retrieval.",
        "",
        "## Overall summary",
        "",
        "| Model | Direction | OFF | Current | Oracle | Current-OFF | OFF-Oracle | Current-Oracle | OFF ratio | OFF ratio after full bank | Top1 match | Sim/utility corr |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {mse_off:.6f} | {mse_current:.6f} | "
            "{mse_oracle:.6f} | {delta_current_off:.6f} | {gain_oracle:.6f} | "
            "{oracle_headroom:.6f} | {oracle_off_ratio:.3f} | "
            "{oracle_off_ratio_after_full} | {top1_match} | {corr} |".format(
                model=row["model"],
                direction=row["direction"],
                mse_off=row["mse_off"],
                mse_current=row["mse_current"],
                mse_oracle=row["mse_oracle"],
                delta_current_off=row["delta_current_off"],
                gain_oracle=row["gain_oracle"],
                oracle_headroom=row["oracle_headroom"],
                oracle_off_ratio=row["oracle_off_ratio"],
                oracle_off_ratio_after_full=fmt(row["oracle_off_ratio_after_full"]),
                top1_match=fmt(row["top1_match"]),
                corr=fmt(row["similarity_utility_corr"]),
            )
        )
    lines += [
        "",
        "Current-OFF > 0 means formal online retrieval hurts; "
        "OFF-Oracle > 0 is the shadow upper-bound gain. "
        "Top1 match is conditioned on oracle selecting an online prototype. The full-bank OFF ratio excludes the initial filling period.",
        "",
        "## Gain and similarity diagnostics",
        "",
        "| Model | Direction | Oracle median | Oracle P25/P75 | Oracle positive ratio | Current median | Current positive ratio | Oracle-positive but current-negative | Current sim - oracle sim | Current top1 loss - oracle loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {omed:.6f} | {op25:.6f}/{op75:.6f} | "
            "{opos:.3f} | {cmed:.6f} | {cpos:.3f} | {flip} | "
            "{sdiff} | {ldiff:.6f} |".format(
                model=row["model"],
                direction=row["direction"],
                omed=row["oracle_gain_median"],
                op25=row["oracle_gain_p25"],
                op75=row["oracle_gain_p75"],
                opos=row["oracle_positive_ratio"],
                cmed=row["current_gain_median"],
                cpos=row["current_positive_ratio"],
                flip=fmt(row["oracle_positive_current_negative_ratio"]),
                sdiff=fmt(row["current_sim_minus_oracle_sim_mean"]),
                ldiff=row["current_top1_loss_minus_oracle_loss_mean"],
            )
        )
    lines += [
        "",
        "Current sim - oracle sim is the cosine ranking margin; the top-1 "
        "similarity is structurally no smaller than the oracle similarity, "
        "so the ratio field is only a descriptive check. The raw per-run "
        "oracle JSON contains the complete candidate loss/similarity arrays "
        "used for the correlation calculation.",
        "",
        "## Prototype usage",
        "",
        "Counts are based on the sample-level oracle sequence. "
        "first/last_selected_step are sample indices; segment length counts "
        "consecutive samples.",
        "",
    ]
    for model in MODELS:
        for direction in DIRECTIONS:
            rows = [
                row for row in usage_rows
                if row["model"] == model and row["direction"] == direction
                and row["selected_count"] > 0
            ]
            if not rows:
                continue
            rows.sort(key=lambda item: item["selected_count"], reverse=True)
            lines.append(f"### {model} {direction}")
            lines.append("")
            lines.append("| prototype | count | ratio | first | last | segments | max segment |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for row in rows:
                lines.append(
                    "| {prototype_id} | {selected_count} | {selected_ratio:.3f} | "
                    "{first_selected_step} | {last_selected_step} | {num_segments} | "
                    "{max_segment_length} |".format(**row)
                )
            lines.append("")
    lines += [
        "## Focused interpretation",
        "",
    ]
    focus = [
        ("PatchTST", "ETTh1_to_ETTh2"),
        ("PatchTST", "ETTm2_to_ETTm1"),
    ]
    for key in focus:
        row = by_key.get(key)
        if row is None:
            continue
        if row["gain_oracle"] < 0.001:
            text = (
                "oracle gain is negligible relative to the MSE scale; this is "
                "Case-B-like and the fixed prototypes contain little reusable "
                "correction for this transfer"
            )
        elif row["oracle_off_ratio"] >= 0.35:
            text = (
                "oracle has useful but conditional value; the high OFF fraction "
                "makes selective reuse important (Case-C-like)"
            )
        elif row["oracle_headroom"] >= 0.01:
            text = (
                "oracle has a visible advantage over formal retrieval, so the "
                "content is useful and routing leaves measurable headroom "
                "(Case-A-like)"
            )
        else:
            text = "oracle gain exists but is small and routing headroom is limited"
        lines.append(f"- {key[0]} {key[1]}: {text}.")
    lines += [
        "",
        "## Interpretation",
        "",
    ]
    for key, row in by_key.items():
        model, direction = key
        if row["gain_oracle"] < 0.001:
            interpretation = (
                "oracle gain is negligible at the full-stream MSE scale "
                "(Case-B-like)"
            )
        elif row["gain_oracle"] > 0 and row["oracle_headroom"] > 0:
            if row["oracle_off_ratio"] >= 0.5:
                interpretation = (
                    "conditional value: many samples prefer OFF, so selective "
                    "reuse/abstention is more important than always-on retrieval"
                )
            elif row["oracle_headroom"] >= 0.01:
                interpretation = (
                    "prototype content has useful potential and current routing "
                    "still leaves visible headroom"
                )
            else:
                interpretation = (
                    "oracle gain exists but the remaining routing headroom is modest"
                )
        else:
            interpretation = (
                "oracle does not show a positive aggregate advantage over OFF"
            )
        lines.append(f"- {model} {direction}: {interpretation}.")
    lines += [
        "",
        "The decisive comparison is Oracle versus OFF. A large positive "
        "OFF-Oracle with a large Current-Oracle gap indicates reusable "
        "corrections whose query-key routing is wrong. If OFF-Oracle is small, "
        "changing the router alone is unlikely to solve the problem. A high "
        "OFF ratio indicates conditional online value and the need to abstain.",
        "",
        "## Files",
        "",
        "- oracle_memory_summary.csv",
        "- oracle_prototype_usage.csv",
        "- oracle_sample_diagnostics.csv",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=Path("results/tpa_oracle_memory_diagnostic_20260829_by_model"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/TPA_oracle_memory_diagnostic_2026-08-29.md"),
    )
    args = parser.parse_args()
    root = args.result_root
    output_dir = args.output_dir or root
    groups = find_diag_files(root)
    if not groups:
        raise SystemExit(f"no oracle diagnostic files found below {root}")
    summaries = []
    usage_rows = []
    sample_rows = []
    for model, direction, path in groups:
        summary, usage, samples = summarize_group(model, direction, path)
        summaries.append(summary)
        usage_rows.extend(usage)
        sample_rows.extend(samples)
    summaries.sort(
        key=lambda row: (
            MODELS.index(row["model"]),
            DIRECTIONS.index(row["direction"]),
        )
    )
    usage_rows.sort(
        key=lambda row: (
            MODELS.index(row["model"]),
            DIRECTIONS.index(row["direction"]),
            -row["selected_count"],
            row["prototype_id"],
        )
    )
    sample_rows.sort(
        key=lambda row: (
            MODELS.index(row["model"]),
            DIRECTIONS.index(row["direction"]),
            row["sample_idx"],
        )
    )
    write_csv(
        output_dir / "oracle_memory_summary.csv",
        summaries,
        [
            "model", "direction", "mse_off", "mse_current", "mse_oracle",
            "delta_current_off", "gain_oracle", "oracle_headroom",
            "oracle_off_ratio", "oracle_off_ratio_after_full", "n_full_bank_samples", "off_num_segments", "off_max_segment_length", "top1_match", "similarity_utility_corr",
            "oracle_gain_median", "oracle_gain_std", "oracle_gain_p25",
            "oracle_gain_p75", "oracle_positive_ratio", "current_gain_mean",
            "current_gain_median", "current_gain_std", "current_gain_p25",
            "current_gain_p75", "current_positive_ratio",
            "oracle_positive_current_negative_ratio",
            "current_sim_minus_oracle_sim_mean",
            "current_sim_ge_oracle_sim_ratio",
            "current_top1_loss_minus_oracle_loss_mean", "n_samples",
        ],
    )
    write_csv(
        output_dir / "oracle_prototype_usage.csv",
        usage_rows,
        [
            "model", "direction", "prototype_id", "selected_count",
            "selected_ratio", "first_selected_step", "last_selected_step",
            "num_segments", "max_segment_length",
        ],
    )
    write_csv(
        output_dir / "oracle_sample_diagnostics.csv",
        sample_rows,
        [
            "model", "direction", "sample_idx", "online_count", "L_off", "L_current", "L_oracle",
            "oracle_id", "current_top1_id", "current_top1_similarity",
            "oracle_similarity", "oracle_gain", "current_gain", "current_top1_loss",
        ],
    )
    make_report(summaries, usage_rows, args.report, root)
    print(f"wrote {output_dir / 'oracle_memory_summary.csv'}")
    print(f"wrote {output_dir / 'oracle_prototype_usage.csv'}")
    print(f"wrote {output_dir / 'oracle_sample_diagnostics.csv'}")
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()
