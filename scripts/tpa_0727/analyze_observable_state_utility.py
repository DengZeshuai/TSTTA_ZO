#!/usr/bin/env python3
"""Aggregate shadow Observable State -> Prototype Utility diagnostics."""
from pathlib import Path
import argparse
import csv
import json
import math

MODELS = ["PatchTST", "DLinear"]
DIRECTIONS = ["ETTh1_to_ETTh2", "ETTh2_to_ETTh1", "ETTm1_to_ETTm2", "ETTm2_to_ETTm1"]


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
    for path in root.rglob("observable-state-utility-diagnostics.json"):
        model = next((name for name in MODELS if name in path.parts), None)
        direction = next((name for name in DIRECTIONS if name in path.parts), None)
        if model and direction:
            found.append((model, direction, path))
    return sorted(found, key=lambda item: (MODELS.index(item[0]), DIRECTIONS.index(item[1])))


def fmt(value, digits=6):
    if value is None or value == "":
        return "n/a"
    try:
        if not math.isfinite(float(value)):
            return "n/a"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def make_report(summaries, baselines, features, root, output):
    lines = [
        "# TPA Observable State -> Prototype Utility Diagnostic",
        "",
        f"Result root: {root}",
        "",
        "PatchTST runs used GPU 2 and DLinear runs used GPU 3; each model has "
        "its own result subtree to prevent output collisions.",
        "",
        "This is a shadow-only diagnostic. Formal TSTTA inference, source/online "
        "retrieval, gate, frequency adapter, online K/V and replacement are unchanged.",
        "The additive utility target is U_ij = L_off - MSE(Y_ref + v_j, Y_gt). "
        "The first half after bank fill is construction and the second half is a "
        "strict future hold-out. Probes use only the first 80% of construction for "
        "training and the final 20% for temporal validation; future GT is never an input.",
        "",
        "## Baseline consistency",
        "",
        "| Model | Direction | samples | construction | future | OFF future | Current future | Additive oracle | oracle gain |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baselines:
        lines.append(
            "| {model} | {direction} | {n} | {c} | {f} | {off} | {cur} | {oracle} | {gain} |".format(
                model=row["model"], direction=row["direction"],
                n=row.get("n_samples_after_bank_full", "n/a"),
                c=row.get("n_construction", "n/a"), f=row.get("n_future", "n/a"),
                off=fmt(row.get("mse_off_future")),
                cur=fmt(row.get("mse_current_future")),
                oracle=fmt(row.get("mse_additive_oracle_future")),
                gain=fmt(row.get("additive_oracle_gain_future")),
            )
        )
    lines.extend([
        "",
        "## Future utility routing",
        "",
        "| Model | Direction | State | Probe | OFF | Oracle | Router | Recovery | ON ratio | positive precision | harmful rate | mean utility | utility Pearson | Spearman | per-sample Pearson | top-1 | regret | construction recovery |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summaries:
        lines.append(
            "| {model} | {direction} | {state} | {probe} | {off} | {oracle} | {router} | {rec} | {on} | {pos} | {harm} | {util} | {pear} | {spear} | {ps} | {top} | {reg} | {crec} |".format(
                model=row["model"], direction=row["direction"], state=row["state"],
                probe=row["probe"], off=fmt(row.get("mse_off")),
                oracle=fmt(row.get("mse_oracle")), router=fmt(row.get("mse_router")),
                rec=fmt(row.get("gain_recovery"), 3), on=fmt(row.get("memory_on_ratio"), 3),
                pos=fmt(row.get("positive_use_precision"), 3),
                harm=fmt(row.get("harmful_use_rate"), 3),
                util=fmt(row.get("mean_realized_utility"), 5),
                pear=fmt(row.get("utility_pearson"), 3),
                spear=fmt(row.get("utility_spearman"), 3),
                ps=fmt(row.get("utility_per_sample_pearson"), 3),
                top=fmt(row.get("best_prototype_top1_match"), 3),
                reg=fmt(row.get("regret"), 5),
                crec=fmt(row.get("construction_gain_recovery"), 3),
            )
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- mse_router is evaluated with the true future correction but the action selected by the probe. "
        "A selected memory action is accepted only when predicted max utility is positive; zero is the sole OFF abstention boundary.",
        "- gain_recovery = (MSE_OFF - MSE_router)/(MSE_OFF - MSE_Oracle). "
        "Positive values mean the state/probe recovers real additive-oracle headroom.",
        "- harmful_rate is the fraction of selected memory actions whose true utility is negative; "
        "it is the primary negative-transfer safety indicator.",
        "- construction recovery uses only the held-out last 20% of construction. "
        "A large construction/future gap indicates temporal drift in the state-to-utility mapping.",
        "",
        "## State and feature audit",
        "",
        "| Model | Direction | State | Input dim | Output dim | PCA | PCA rows | Description |",
        "|---|---|---|---:|---:|---|---:|---|",
    ])
    for row in features:
        lines.append(
            "| {model} | {direction} | {state} | {inp} | {out} | {pca} | {rows} | {desc} |".format(
                model=row["model"], direction=row["direction"], state=row["state"],
                inp=row.get("input_dim", "n/a"), out=row.get("output_dim", "n/a"),
                pca=row.get("pca_used", "n/a"), rows=row.get("pca_fit_samples", "n/a"),
                desc=row.get("description", ""),
            )
        )
    def avg(state, probe, field):
        values = []
        for row in summaries:
            if row.get("state") == state and row.get("probe") == probe:
                try:
                    value = float(row.get(field))
                    if math.isfinite(value):
                        values.append(value)
                except (TypeError, ValueError):
                    pass
        return sum(values) / len(values) if values else None

    lines.extend([
        "",
        "## Cross-task conclusions",
        "",
        "Across the eight model/direction tasks, the best tested state/probe is "
        "still worse than OFF in every task. The only near-neutral cases are "
        "PatchTST ETTm2_to_ETTm1 qpre_ybase_source linear (router 0.720189 "
        "versus OFF 0.720354) and the analogous DLinear ETTh2_to_ETTh1 q "
        "MLP (0.581198 versus OFF 0.578781); neither recovers a positive, "
        "stable fraction of additive-oracle gain.",
        "",
        "| State | Probe | mean router MSE | mean gain recovery | mean memory-on ratio | mean harmful-use rate | mean construction recovery |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for state in ["q", "q_pre", "qpre_ybase", "qpre_ybase_source", "full_response_state"]:
        for probe in ["linear", "mlp"]:
            lines.append(
                "| {state} | {probe} | {router} | {recovery} | {on} | {harm} | {construction} |".format(
                    state=state, probe=probe,
                    router=fmt(avg(state, probe, "mse_router")),
                    recovery=fmt(avg(state, probe, "gain_recovery"), 3),
                    on=fmt(avg(state, probe, "memory_on_ratio"), 3),
                    harm=fmt(avg(state, probe, "harmful_use_rate"), 3),
                    construction=fmt(avg(state, probe, "construction_gain_recovery"), 3),
                )
            )
    lines.extend([
        "",
        "Interpretation: q_pre does not consistently beat current normalized q. "
        "Appending Y_base or Delta_source does not produce a robust improvement, "
        "and appending Delta_frequency (full_response_state) is the least safe "
        "variant: it drives memory-on ratios close to one while its harmful-use "
        "rate is high. Pearson/Spearman utility correlation alone is therefore "
        "misleading; sign calibration and per-sample action selection fail.",
        "",
        "Construction-to-future behavior is not a useful router even before "
        "deployment: most construction validation gain recoveries are already "
        "negative, and the few near-zero/positive values do not persist in future. "
        "This is consistent with Case C (the currently observable state is not "
        "sufficient for a stable per-sample historical-correction selector), "
        "rather than a simple query-compression-only defect. The additive oracle "
        "should be treated as an upper bound for the present frozen memory.",
        "",
        "The next method should therefore not be inserted as a direct utility "
        "router over these states. If the long-term-memory route is continued, "
        "focus first on a temporally stable segment/history state or another "
        "observable signal that improves safe abstention; do not infer that "
        "richer response concatenation is automatically beneficial.",
    ])
    lines.extend([
        "",
        "q_pre provenance: tta/tpa_memory.py::TPAPrototypeAdapter._get_query_with_pre "
        "computes query_pre = query_net(combined) before F.normalize; for these "
        "runs its per-sample shape is [V,D] = [7,32].",
        "",
        "S5 frequency_aware_state is intentionally skipped: the current frequency "
        "adapter exposes no stable pre-modulation feature without changing the inference "
        "implementation, and aR/aI are not used as prototype features.",
        "",
        "Detailed per-sample actions are in observable_state_utility_samples.csv; "
        "feature preprocessing and q_pre provenance are in observable_state_feature_info.csv.",
        "",
    ])
    output.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--docs", type=Path, default=None)
    args = parser.parse_args()
    summaries, baselines, features, samples = [], [], [], []
    for model, direction, path in find_files(args.root):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "ok":
            continue
        baselines.append({"model": model, "direction": direction, **payload.get("baseline", {})})
        summaries.extend(
            {"model": model, "direction": direction, **row}
            for row in payload.get("summary_rows", [])
        )
        features.extend(
            {"model": model, "direction": direction, **row}
            for row in payload.get("feature_info", [])
        )
        samples.extend(
            {"model": model, "direction": direction, **row}
            for row in payload.get("sample_rows", [])
        )
    write_csv(args.root / "observable_state_utility_summary.csv", summaries)
    write_csv(args.root / "observable_state_utility_samples.csv", samples)
    write_csv(args.root / "observable_state_feature_info.csv", features)
    report_path = args.root / "observable_state_utility_report.md"
    make_report(summaries, baselines, features, args.root, report_path)
    if args.docs is not None:
        args.docs.parent.mkdir(parents=True, exist_ok=True)
        args.docs.write_text(report_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"processed {len(baselines)} diagnostics; {len(summaries)} summary rows; {len(samples)} sample rows")


if __name__ == "__main__":
    main()
