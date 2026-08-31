#!/usr/bin/env python3
"""Summarize TPA runs and diagnose source/online prototype contributions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def retrieve_correction_with_similarity(query, keys, values, temperature=10.0):
    if keys.shape[1] == 0:
        return (
            query.new_zeros(query.shape[0], values.shape[-1], query.shape[1]),
            query.new_zeros(query.shape[0], query.shape[1]),
        )
    keys = F.normalize(keys, p=2, dim=-1)
    similarity = torch.einsum("bvd,vnd->bvn", query, keys)
    weights = F.softmax(temperature * similarity, dim=-1)
    correction = torch.einsum(
        "bvn,vnh->bvh", weights, values
    ).permute(0, 2, 1)
    return correction, (weights * similarity).sum(dim=-1)


def retrieve_correction(query, keys, values, temperature=10.0):
    return retrieve_correction_with_similarity(
        query, keys, values, temperature=temperature
    )[0]


def apply_fixed_online_gate(y_base, source_delta, correction, similarity):
    similarity_factor = F.relu(similarity).square()
    safe_norm = (y_base + source_delta).square().mean(dim=1).sqrt()
    online_norm = correction.square().mean(dim=1).sqrt()
    eps = torch.finfo(correction.dtype).eps
    norm_factor = safe_norm / (safe_norm + online_norm + eps)
    gate = similarity_factor * norm_factor
    return correction * gate.unsqueeze(1), gate, similarity_factor, norm_factor


def replay_mse(query, y_base, y_gt, baseline_delta, keys, values, temperature=10.0):
    correction = retrieve_correction(
        query, keys, values, temperature=temperature
    )
    return float(F.mse_loss(y_base + baseline_delta + correction, y_gt).item())


def mean_pair_cosine(keys):
    if keys.shape[1] < 2:
        return ""
    normalized = F.normalize(keys.float(), p=2, dim=-1)
    cosine = torch.einsum("vnd,vmd->vnm", normalized, normalized).mean(0)
    mask = ~torch.eye(cosine.shape[0], dtype=torch.bool)
    return float(cosine[mask].mean().item())


def load_split_metrics(run_dir):
    paths = list(run_dir.glob("*-split-metrics.json"))
    if not paths:
        return {}
    metrics = json.loads(paths[0].read_text())
    flattened = {}
    for split_name, values in metrics.items():
        flattened[f"stream_{split_name}_n"] = values["n_samples"]
        flattened[f"stream_{split_name}_mse"] = values["mse"]
        flattened[f"stream_{split_name}_mae"] = values["mae"]
    return flattened


def summarize_tpa(run_dir):
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    gate_enabled = config["TTA"]["TPA"].get("ONLINE_GATE_ENABLED", False)
    delayed_admission = config["TTA"]["TPA"].get(
        "DELAYED_ADMISSION_ENABLED", False
    )
    shadow_frequency = config["TTA"]["TPA"].get(
        "SHADOW_FREQUENCY_DIAGNOSTIC", False
    )
    result_path = next(run_dir.glob("*_results.csv"))
    with result_path.open(newline="") as file:
        result = list(csv.DictReader(file))[-1]
    update_path = next(run_dir.glob("*-prototype-updates.json"))
    updates = json.loads(update_path.read_text())
    accepted = [item for item in updates if item["accepted"]]
    gains = np.asarray(
        [
            item["baseline_replay_mse"] - item["best_replay_mse"]
            for item in accepted
        ],
        dtype=np.float64,
    )

    state_path = next(run_dir.glob("*-prototype-state.pt"))
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    adapter = state["adapter"]
    memory_state = state["memory"]
    memory_semantics = memory_state.get("memory_semantics", "legacy_v3")
    anchors = memory_state["anchors"]["records"]
    has_anchors = bool(anchors)
    valid = adapter["online_valid"]
    source_keys = adapter["static_keys"]
    source_values = adapter["static_values"]
    online_keys = adapter["online_keys"][:, valid]
    online_values = adapter["online_values"][:, valid]
    replay_metrics = {
        "online_key_mean_pair_cosine": mean_pair_cosine(online_keys),
        "source_value_rms": float(source_values.float().pow(2).mean().sqrt()),
        "online_value_rms": (
            float(online_values.float().pow(2).mean().sqrt())
            if online_values.numel()
            else ""
        ),
    }
    if has_anchors:
        query = torch.stack([item["query"] for item in anchors])
        y_base = torch.stack([item["y_base"] for item in anchors])
        y_gt = torch.stack([item["y_gt"] for item in anchors])
        if "source_delta" in anchors[0]:
            source_delta = torch.stack(
                [item["source_delta"] for item in anchors]
            )
            zeros = torch.zeros_like(source_delta)
            base_mse = float(F.mse_loss(y_base, y_gt).item())
            source_mse = float(F.mse_loss(y_base + source_delta, y_gt).item())
            online_delta_raw, online_similarity = (
                retrieve_correction_with_similarity(
                    query, online_keys, online_values
                )
            )
            if gate_enabled:
                (
                    online_delta,
                    online_gate,
                    similarity_factor,
                    norm_factor,
                ) = apply_fixed_online_gate(
                    y_base,
                    source_delta,
                    online_delta_raw,
                    online_similarity,
                )
            else:
                online_delta = online_delta_raw
                online_gate = torch.ones_like(online_similarity)
                similarity_factor = torch.ones_like(online_similarity)
                norm_factor = torch.ones_like(online_similarity)
            online_mse = float(
                F.mse_loss(y_base + online_delta, y_gt).item()
            )
            combined_mse = float(
                F.mse_loss(y_base + source_delta + online_delta, y_gt).item()
            )
            replay_metrics.update({
                "anchor_base_mse": base_mse,
                "anchor_source_only_mse": source_mse,
                "anchor_online_only_mse": online_mse,
                "anchor_source_online_mse": combined_mse,
                "anchor_combined_mse": combined_mse,
                "anchor_source_delta_rms": float(
                    source_delta.float().pow(2).mean().sqrt()
                ),
                "anchor_online_delta_rms": float(
                    online_delta.float().pow(2).mean().sqrt()
                ),
                "anchor_online_delta_raw_rms": float(
                    online_delta_raw.float().pow(2).mean().sqrt()
                ),
                "anchor_online_similarity_mean": float(
                    online_similarity.float().mean()
                ),
                "anchor_online_gate_mean": float(online_gate.float().mean()),
                "anchor_similarity_factor_mean": float(
                    similarity_factor.float().mean()
                ),
                "anchor_norm_factor_mean": float(norm_factor.float().mean()),
                "anchor_target_residual_rms": float(
                    (y_gt - y_base - source_delta)
                    .float()
                    .pow(2)
                    .mean()
                    .sqrt()
                ),
                "source_interference_vs_online_pct": 100.0
                * (combined_mse - online_mse)
                / online_mse,
            })
        else:
            adapter_delta = torch.stack(
                [item["adapter_delta"] for item in anchors]
            )
            source_mse = replay_mse(
                query, y_base, y_gt, adapter_delta, source_keys, source_values
            )
            online_mse = replay_mse(
                query, y_base, y_gt, adapter_delta, online_keys, online_values
            )
            combined_mse = replay_mse(
                query,
                y_base,
                y_gt,
                adapter_delta,
                torch.cat([source_keys, online_keys], dim=1),
                torch.cat([source_values, online_values], dim=1),
            )
            freq_only_mse = float(
                F.mse_loss(y_base + adapter_delta, y_gt).item()
            )
            replay_metrics.update({
                "anchor_freq_only_mse": freq_only_mse,
                "anchor_source_only_mse": source_mse,
                "anchor_online_only_mse": online_mse,
                "anchor_combined_mse": combined_mse,
                "source_interference_vs_online_pct": 100.0
                * (combined_mse - online_mse)
                / online_mse,
            })

    split_metrics = load_split_metrics(run_dir)
    train_end = int(split_metrics.get("stream_train_n", 0))
    val_end = train_end + int(split_metrics.get("stream_val_n", 0))
    accepted_by_split = {"train": 0, "val": 0, "test": 0}
    for item in accepted:
        sample_id = int(item["candidate_id"])
        split = "train" if sample_id < train_end else (
            "val" if sample_id < val_end else "test"
        )
        accepted_by_split[split] += 1

    row = {
        "run": run_dir.name,
        "direction": run_dir.parent.name,
        "method": "TPA",
        "memory_semantics": memory_semantics,
        "seed": config["SEED"],
        "test_ids": str(config["DATA"]["TEST_VEHICLE_IDS"]),
        "distill_mode": config["TTA"]["TPA"]["DISTILL_MODE"],
        "bank_mode": config["TTA"]["TPA"].get("BANK_MODE", "source_online"),
        "online_gate_enabled": gate_enabled,
        "delayed_admission_enabled": delayed_admission,
        "shadow_frequency_diagnostic": shadow_frequency,
        "replacement_enabled": config["TTA"]["TPA"].get(
            "REPLACEMENT_ENABLED", True
        ),
        "source_lr": config["TTA"]["SOLVER"]["BASE_LR"],
        "online_lr": config["TTA"]["DUAL"]["COBA_ONLINE_LR"],
        "test_mse": float(result["mse_after_tta"]),
        "test_mae": float(result["mae_after_tta"]),
        "proposals": len(updates),
        "accepted": len(accepted),
        "accepted_train": accepted_by_split["train"],
        "accepted_val": accepted_by_split["val"],
        "accepted_test": accepted_by_split["test"],
        "acceptance_rate": len(accepted) / len(updates) if updates else 0.0,
        "mean_accepted_gain": float(gains.mean()) if len(gains) else "",
        "fraction_gain_lt_1e-4": (
            float((gains < 1e-4).mean()) if len(gains) else ""
        ),
        "mean_coherence_accepted": (
            float(np.mean([item["distill_coherence"] for item in accepted]))
            if accepted
            else ""
        ),
        "mean_validation_lag": (
            float(np.mean([
                item["validation_batch_first_id"]
                - item["origin_batch_last_id"]
                for item in updates
                if "validation_batch_first_id" in item
            ]))
            if any("validation_batch_first_id" in item for item in updates)
            else ""
        ),
    }
    row.update(replay_metrics)
    row.update(split_metrics)
    return row


def summarize_no_tta(run_dir):
    mse_path = run_dir / "test_mse.npy"
    mae_path = run_dir / "test_mae.npy"
    return {
        "run": run_dir.name,
        "direction": run_dir.parent.name,
        "method": "NoTTA",
        "seed": 0,
        "test_ids": "source" if "source" in run_dir.name else "target",
        "distill_mode": "none",
        "source_lr": "",
        "online_lr": "",
        "test_mse": float(np.load(mse_path).mean()),
        "test_mae": float(np.load(mae_path).mean()),
    }


def summarize_result_only(run_dir):
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    result_path = next(run_dir.glob("*_results.csv"))
    with result_path.open(newline="") as file:
        result = list(csv.DictReader(file))[-1]
    row = {
        "run": run_dir.name,
        "direction": run_dir.parent.name,
        "method": config["TTA"]["METHOD"],
        "seed": config["SEED"],
        "test_ids": str(config["DATA"].get("TEST_VEHICLE_IDS", "")),
        "distill_mode": "none",
        "source_lr": config["TTA"]["SOLVER"]["BASE_LR"],
        "online_lr": config["TTA"]["DUAL"]["COBA_ONLINE_LR"],
        "test_mse": float(result["mse_after_tta"]),
        "test_mae": float(result["mae_after_tta"]),
    }
    row.update(load_split_metrics(run_dir))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = []
    run_dirs = sorted({path.parent for path in args.root.rglob("config.yaml")})
    for run_dir in run_dirs:
        if list(run_dir.glob("*-prototype-state.pt")):
            rows.append(summarize_tpa(run_dir))
        elif (run_dir / "test_mse.npy").exists():
            rows.append(summarize_no_tta(run_dir))
        elif (run_dir / "config.yaml").exists() and list(
            run_dir.glob("*_results.csv")
        ):
            rows.append(summarize_result_only(run_dir))
    fields = sorted({key for row in rows for key in row})
    output = args.output or args.root / "analysis_summary.csv"
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
