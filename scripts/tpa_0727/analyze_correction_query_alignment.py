
from pathlib import Path
import argparse
import csv
import json

MODELS = ["PatchTST", "DLinear"]
DIRECTIONS = [
    "ETTh1_to_ETTh2",
    "ETTh2_to_ETTh1",
    "ETTm1_to_ETTm2",
    "ETTm2_to_ETTm1",
]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def find_files(root):
    found = []
    for path in root.rglob("prototype-representation-diagnostics.json"):
        model = next((name for name in MODELS if name in path.parts), None)
        direction = next((name for name in DIRECTIONS if name in path.parts), None)
        if model and direction:
            found.append((model, direction, path))
    return sorted(
        found,
        key=lambda item: (MODELS.index(item[0]), DIRECTIONS.index(item[1])),
    )


def fmt(value, digits=6):
    if value is None or value == "":
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def flatten_confusions(model, direction, matrices):
    rows = []
    for method, matrix in matrices.items():
        for true_id, values in enumerate(matrix):
            for predicted_id, count in enumerate(values):
                rows.append(
                    {
                        "model": model,
                        "direction": direction,
                        "method": method,
                        "true_cluster": true_id,
                        "predicted_cluster": predicted_id,
                        "count": count,
                    }
                )
    return rows


def route_interpretation(summary):
    oracle_gain = summary.get("oracle_gain")
    if oracle_gain is None or float(oracle_gain) <= 1e-8:
        return "oracle gain is negligible; routing conclusions are not identifiable"
    centroid = float(summary.get("gain_recovery_centroid") or 0.0)
    linear = float(summary.get("gain_recovery_linear") or 0.0)
    mlp = float(summary.get("gain_recovery_mlp") or 0.0)
    if centroid >= 0.8:
        return "centroid routing is close to oracle (key formation/routing is the main remaining gap)"
    if linear >= 0.8 and linear > centroid + 0.1:
        return "linear probe is much better than cosine centroid (q contains information but cosine routing is mismatched)"
    if mlp >= 0.8 and mlp > linear + 0.1:
        return "MLP is much better than linear (q-to-correction relation is nonlinear)"
    if max(centroid, linear, mlp) < 0.3:
        return "all frozen-q routers are far from oracle (q lacks correction-aware information)"
    return "frozen q has partial correction information, but no tested router closes the oracle gap"


def make_report(summaries, root, output):
    lines = [
        "# TPA correction-query alignment diagnostic",
        "",
        f"Result root: {root}",
        "",
        "This is a shadow-only diagnostic. Formal query network, source/online "
        "banks, frequency adapter, gate and online K/V are unchanged. "
        "Correction labels use construction-only additive oracle values; "
        "future labels and MSE use GT only for evaluation/oracle selection.",
        "The per-variable frozen q is flattened and L2-normalized for this "
        "diagnostic centroid/probe geometry.",
        "",
        "## Future routing and gain recovery",
        "",
        "| Model | Direction | OFF | Current | Oracle | Centroid | Linear | MLP | centroid recovery | linear recovery | MLP recovery | centroid acc | linear acc | MLP acc | temporal q cos | q-v Spearman |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {off} | {current} | {oracle} | "
            "{centroid} | {linear} | {mlp} | {rc} | {rl} | {rm} | "
            "{ac} | {al} | {am} | {temporal} | {corr} |".format(
                model=row["model"],
                direction=row["direction"],
                off=fmt(row.get("mse_off")),
                current=fmt(row.get("mse_current")),
                oracle=fmt(row.get("mse_oracle")),
                centroid=fmt(row.get("mse_corr_centroid")),
                linear=fmt(row.get("mse_linear_probe")),
                mlp=fmt(row.get("mse_mlp_probe")),
                rc=fmt(row.get("gain_recovery_centroid")),
                rl=fmt(row.get("gain_recovery_linear")),
                rm=fmt(row.get("gain_recovery_mlp")),
                ac=fmt(row.get("centroid_accuracy"), 3),
                al=fmt(row.get("linear_accuracy"), 3),
                am=fmt(row.get("mlp_accuracy"), 3),
                temporal=fmt(row.get("temporal_q_similarity_mean"), 3),
                corr=fmt(row.get("q_correction_geometry_corr"), 3),
            )
        )
    lines.extend(
        [
            "",
            "Gain recovery is (MSE_off - MSE_router) / (MSE_off - MSE_oracle); "
            "values near 1 mean the router recovers most of the oracle headroom.",
            "",
            "## Per-direction interpretation",
            "",
        ]
    )
    for row in summaries:
        lines.append(
            f"- **{row['model']} {row['direction']}**: "
            f"{route_interpretation(row)}."
        )
    lines.extend(
        [
            "",
            "## Q-space geometry",
            "",
            "| Model | Direction | construction intra | future intra | positive inter centroid | intra-inter margin | temporal mean/median/min/max | null construction/future |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {ci} | {fi} | {inter} | {margin} | "
            "{tm}/{tmed}/{tmin}/{tmax} | {nc}/{nf} |".format(
                model=row["model"],
                direction=row["direction"],
                ci=fmt(row.get("q_intra_construction_mean"), 3),
                fi=fmt(row.get("q_intra_future_mean"), 3),
                inter=fmt(row.get("q_inter_centroid_cos_positive_mean"), 3),
                margin=fmt(row.get("q_intra_inter_margin_positive"), 3),
                tm=fmt(row.get("temporal_q_similarity_mean"), 3),
                tmed=fmt(row.get("temporal_q_similarity_median"), 3),
                tmin=fmt(row.get("temporal_q_similarity_min"), 3),
                tmax=fmt(row.get("temporal_q_similarity_max"), 3),
                nc=row.get("null_construction_count", "n/a"),
                nf=row.get("null_future_count", "n/a"),
            )
        )
    lines.extend(
        [
            "",
            "The correction-derived centroids, linear probe and MLP are "
            "diagnostic only. No router is inserted into formal TSTTA.",
            "",
            "Detailed cluster statistics, sample predictions and confusion "
            "matrices are in the CSV files generated next to this report.",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    summaries = []
    clusters = []
    samples = []
    confusions = []
    for model, direction, path in find_files(args.root):
        payload = json.loads(path.read_text(encoding="utf-8"))
        alignment = payload.get("alignment")
        if not alignment or alignment.get("status") != "ok":
            continue
        row = {"model": model, "direction": direction, **alignment.get("summary", {})}
        summaries.append(row)
        clusters.extend(
            {"model": model, "direction": direction, **cluster}
            for cluster in alignment.get("cluster_stats", [])
        )
        samples.extend(
            {"model": model, "direction": direction, **sample}
            for sample in alignment.get("sample_rows", [])
        )
        confusions.extend(
            flatten_confusions(model, direction, alignment.get("confusion_matrices", {}))
        )
    write_csv(args.root / "correction_query_alignment_summary.csv", summaries)
    write_csv(args.root / "correction_cluster_q_stats.csv", clusters)
    write_csv(args.root / "correction_query_probe_samples.csv", samples)
    write_csv(args.root / "correction_cluster_confusion_matrix.csv", confusions)
    make_report(
        summaries,
        args.root,
        args.root / "correction_query_alignment_report.md",
    )
    print(f"processed {len(summaries)} alignment diagnostics")


if __name__ == "__main__":
    main()
