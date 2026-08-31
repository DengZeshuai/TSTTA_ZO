"""TPA runner: CoBA-TF adaptation with delayed online prototype management."""

from copy import deepcopy
import json
import os

import torch
import torch.nn.functional as F

from models.forecast import forecast
from utils.misc import prepare_inputs
from tta.coba import Adapter as CoBAAdapter
from tta.loss import CoBA_Loss
from tta.tpa_memory import TPAOnlineMemory, TPAPrototypeAdapter


class Adapter(CoBAAdapter):
    """Add prototype admission after each fully labeled delayed batch."""

    def _pretrain_adapter(self):
        """Run the legacy source pretraining and optionally collect source q."""

        super()._pretrain_adapter()
        self.query_source_observations = []
        self.query_target_observations = []
        self.static_counterfactual_batches = []
        if not self.cfg.TTA.TPA.QUERY_DIAGNOSTIC_ENABLED:
            return
        self._switch_model_to_eval()
        with torch.no_grad():
            for inputs in self.tta_train_loader:
                enc_history = prepare_inputs(inputs)[0]
                y_base, _ = forecast(
                    self.cfg,
                    inputs,
                    self.model,
                    self.norm_module,
                )
                query = self.cali.out_cali._get_query(enc_history, y_base)
                self.query_source_observations.append(query.detach().cpu())

    def __init__(self, cfg, model, norm_module=None):
        if cfg.TTA.DUAL.CALI_NAME != "TPAPrototypeAdapter":
            raise ValueError(
                "TPA requires TTA.DUAL.CALI_NAME=TPAPrototypeAdapter."
            )
        if cfg.TTA.DUAL.CALI_INPUT_ENABLE:
            raise ValueError("TPA currently requires CALI_INPUT_ENABLE=False.")
        if not cfg.TTA.DUAL.CALI_OUTPUT_ENABLE:
            raise ValueError("TPA requires CALI_OUTPUT_ENABLE=True.")
        if not cfg.TTA.DUAL.COBA_ONLINE_ENABLED:
            raise ValueError("TPA requires COBA_ONLINE_ENABLED=True.")
        super().__init__(cfg, model, norm_module=norm_module)
        if not isinstance(self.cali.out_cali, TPAPrototypeAdapter):
            raise TypeError("The constructed output adapter is not a TPA adapter.")
        # Source knowledge is immutable after offline pretraining. The online
        # optimizer already contains only frequency-adapter parameters; these
        # flags also prevent accidental source gradients from accumulating.
        self.cali.out_cali.query_net.requires_grad_(False)
        self.cali.out_cali.static_keys.requires_grad_(False)
        self.cali.out_cali.static_values.requires_grad_(False)
        self.cali.out_cali.source_gate_enabled = bool(
            self.cali.out_cali.source_gate_requested
        )
        self.static_source_mode = cfg.TTA.TPA.STATIC_SOURCE_MODE
        if self.static_source_mode != "none":
            if cfg.TTA.TPA.BANK_MODE != "source_only":
                raise ValueError(
                    "Static source mode requires BANK_MODE=source_only."
                )
            # The source bank was learned above.  From this point onward,
            # static experiments do not emit or update the frequency branch.
            self.cali.out_cali.online_mode = False
            self.cali.out_cali.source_output_enabled = (
                self.static_source_mode == "source"
            )
        if not hasattr(self, "query_source_observations"):
            self.query_source_observations = []
            self.query_target_observations = []
        self.static_counterfactual_batches = []
        self.oracle_memory_diagnostic_enabled = bool(
            cfg.TTA.TPA.ORACLE_MEMORY_DIAGNOSTIC
        )
        self.oracle_sample_diagnostics = []
        self.prototype_representation_diagnostic_enabled = bool(
            cfg.TTA.TPA.PROTOTYPE_REPRESENTATION_DIAGNOSTIC
        )
        self.observable_state_utility_diagnostic_enabled = bool(
            cfg.TTA.TPA.OBSERVABLE_STATE_UTILITY_DIAGNOSTIC
        )
        self.temporal_correction_persistence_diagnostic_enabled = bool(
            cfg.TTA.TPA.TEMPORAL_CORRECTION_PERSISTENCE_DIAGNOSTIC
        )
        self.period_partial_correction_diagnostic_enabled = bool(
            cfg.TTA.TPA.PERIOD_PARTIAL_CORRECTION_DIAGNOSTIC
        )
        self.prototype_representation_samples = []
        self.period_partial_batches = []
        self.tpa_memory = TPAOnlineMemory(
            adapter=self.cali.out_cali,
            anchor_capacity=cfg.TTA.TPA.ANCHOR_CAPACITY,
            distill_mode=cfg.TTA.TPA.DISTILL_MODE,
            legacy_value_mode=cfg.TTA.TPA.LEGACY_VALUE_MODE,
            replay_batch_size=cfg.TTA.TPA.REPLAY_BATCH_SIZE,
            coherence_eps=cfg.TTA.TPA.COHERENCE_EPS,
            replacement_enabled=cfg.TTA.TPA.REPLACEMENT_ENABLED,
            delayed_admission_enabled=cfg.TTA.TPA.DELAYED_ADMISSION_ENABLED,
            prototype_opt_steps=cfg.TTA.TPA.PROTOTYPE_OPT_STEPS,
            prototype_opt_lr=cfg.TTA.TPA.PROTOTYPE_OPT_LR,
            historical_replay_only=cfg.TTA.TPA.HISTORICAL_REPLAY_ONLY,
            diverse_replay_only=cfg.TTA.TPA.DIVERSE_REPLAY_ONLY,
            stop_when_full=cfg.TTA.TPA.STOP_WHEN_FULL,
            online_update_strategy=cfg.TTA.TPA.ONLINE_UPDATE_STRATEGY,
            online_warmup_batches=cfg.TTA.TPA.ONLINE_WARMUP_BATCHES,
            online_max_replacements=cfg.TTA.TPA.ONLINE_MAX_REPLACEMENTS,
            online_value_update_alpha=cfg.TTA.TPA.ONLINE_VALUE_UPDATE_ALPHA,
            online_replace_key=cfg.TTA.TPA.ONLINE_REPLACE_KEY,
            online_value_training=cfg.TTA.TPA.ONLINE_VALUE_TRAINING,
        )
        self.shadow_frequency_enabled = bool(
            cfg.TTA.TPA.SHADOW_FREQUENCY_DIAGNOSTIC
        )
        if (
            (
                self.prototype_representation_diagnostic_enabled
                or self.observable_state_utility_diagnostic_enabled
                or self.temporal_correction_persistence_diagnostic_enabled
                or self.period_partial_correction_diagnostic_enabled
            )
            and not self.shadow_frequency_enabled
        ):
            raise ValueError(
                "Prototype representation/observable-state/temporal diagnostics "
                "require the shadow frequency trajectory."
            )
        self.shadow_frequency_adapter = None
        self.shadow_optimizer = None
        self.shadow_batches = []
        self.shadow_metric_sums = {}
        self.shadow_split_ranges = []
        self.shadow_prediction_next_id = 0
        if self.shadow_frequency_enabled:
            if cfg.TTA.TPA.BANK_MODE != "source_online":
                raise ValueError(
                    "Shadow frequency diagnostics require BANK_MODE=source_online."
                )
            self._initialize_shadow_frequency_adapter()
        unified_suffix = (
            "-unified-1" if cfg.TTA.TPA.UNIFIED_RETRIEVAL_ENABLED else ""
        )
        historical_suffix = (
            "-historical-1" if cfg.TTA.TPA.HISTORICAL_REPLAY_ONLY else ""
        )
        diverse_replay_suffix = (
            "-diverse-replay-1" if cfg.TTA.TPA.DIVERSE_REPLAY_ONLY else ""
        )
        legacy_value_suffix = (
            ""
            if cfg.TTA.TPA.ONLINE_VALUE_TRAINING != "none"
            else (
                f"-value-{cfg.TTA.TPA.LEGACY_VALUE_MODE}"
                if cfg.TTA.TPA.DISTILL_MODE == "legacy_separate_mean"
                else ""
            )
        )
        optimization_suffix = (
            f"-optsteps-{cfg.TTA.TPA.PROTOTYPE_OPT_STEPS}"
            f"-optlr-{cfg.TTA.TPA.PROTOTYPE_OPT_LR:.5f}"
            if cfg.TTA.TPA.DISTILL_MODE in {"optimized", "optimized_mean", "optimized_sample", "legacy_optimized_mean"}
            else ""
        )
        delay_suffix = (
            "-delay-1" if cfg.TTA.TPA.DELAYED_ADMISSION_ENABLED else ""
        )
        shadow_suffix = "-shadow-1" if self.shadow_frequency_enabled else ""
        utility_suffix = (
            "-utility-1" if cfg.TTA.TPA.UTILITY_ROUTING_ENABLED else ""
        )
        strategy_suffix = (
            "" if cfg.TTA.TPA.ONLINE_UPDATE_STRATEGY == "legacy"
            else f"-update-{cfg.TTA.TPA.ONLINE_UPDATE_STRATEGY}"
        )
        max_replacements_suffix = (
            ""
            if cfg.TTA.TPA.ONLINE_VALUE_TRAINING != "none"
            else (
                f"-maxrepl-{cfg.TTA.TPA.ONLINE_MAX_REPLACEMENTS}"
                if cfg.TTA.TPA.ONLINE_MAX_REPLACEMENTS >= 0
                else "-maxrepl-unlimited"
            )
        )
        value_alpha_suffix = (
            ""
            if cfg.TTA.TPA.ONLINE_VALUE_TRAINING != "none"
            else f"-valuealpha-{cfg.TTA.TPA.ONLINE_VALUE_UPDATE_ALPHA:g}"
        )
        replace_key_suffix = (
            "-kv-1" if cfg.TTA.TPA.ONLINE_REPLACE_KEY else ""
        )
        value_training_suffix = (
            f"-vt-{cfg.TTA.TPA.ONLINE_VALUE_TRAINING}"
            if cfg.TTA.TPA.ONLINE_VALUE_TRAINING != "none"
            else ""
        )
        source_gate_suffix = (
            "-sourcegate-1" if cfg.TTA.TPA.SOURCE_GATE_ENABLED else ""
        )
        static_suffix = (
            f"-static-{self.static_source_mode}"
            if self.static_source_mode != "none"
            else ""
        )
        oracle_suffix = (
            "-oracle-1" if self.oracle_memory_diagnostic_enabled else ""
        )
        # The result directory already identifies this shadow diagnostic;
        # keep the generated save name short enough for filesystem limits.
        representation_suffix = ""
        self.save_name = (
            f"tpa-v4-stable-{cfg.TTA.TPA.DISTILL_MODE}"
            f"-src-{cfg.TTA.TPA.N_SOURCE:02d}"
            f"-online-{cfg.TTA.TPA.N_ONLINE:02d}"
            f"-bank-{cfg.TTA.TPA.BANK_MODE}"
            f"-gate-{int(cfg.TTA.TPA.ONLINE_GATE_ENABLED)}"
            f"{delay_suffix}"
            f"{unified_suffix}"
            f"{historical_suffix}"
            f"{diverse_replay_suffix}"
            f"{legacy_value_suffix}"
            f"{optimization_suffix}"
            f"{shadow_suffix}"
            f"{utility_suffix}"
            f"{source_gate_suffix}"
            f"{strategy_suffix}"
            f"{max_replacements_suffix}"
            f"{value_alpha_suffix}"
            f"{replace_key_suffix}"
            f"{value_training_suffix}"
            f"{static_suffix}"
            f"{oracle_suffix}"
            f"{representation_suffix}"
            f"-replace-{int(cfg.TTA.TPA.REPLACEMENT_ENABLED)}"
            f"-lr-{cfg.TTA.DUAL.COBA_ONLINE_LR:.5f}"
        )
        if cfg.TTA.TPA.ONLINE_REPLACE_KEY:
            self.save_name = (
                f"tpa-v4-legacy-kv-oracle-{int(self.oracle_memory_diagnostic_enabled)}"
                f"-lr-{cfg.TTA.DUAL.COBA_ONLINE_LR:.5f}"
            )

    def _initialize_shadow_frequency_adapter(self):
        """Clone the online frequency branch before target-stream updates."""

        self.shadow_frequency_adapter = deepcopy(self.cali.out_cali)
        self.shadow_frequency_adapter.requires_grad_(False)
        self.shadow_frequency_adapter.online_mode = True
        shadow_params = self.shadow_frequency_adapter.get_optim_params()
        for parameter in shadow_params:
            parameter.requires_grad_(True)
        self.shadow_frequency_adapter.eval()
        self.shadow_optimizer = torch.optim.Adam(
            shadow_params,
            lr=self.cfg.TTA.DUAL.COBA_ONLINE_LR,
            weight_decay=self.cfg.SOLVER.WEIGHT_DECAY,
        )

        split_lengths = getattr(
            self.test_loader.dataset, "split_lengths", None
        )
        if not split_lengths:
            split_lengths = {"test": len(self.test_loader.dataset)}
        start = 0
        for split_name, length in split_lengths.items():
            end = start + int(length)
            self.shadow_split_ranges.append((split_name, start, end))
            self.shadow_metric_sums[split_name] = {"n_samples": 0}
            start = end
        self.shadow_metric_sums["overall"] = {"n_samples": 0}

    def _shadow_split_name(self, sample_id):
        for split_name, start, end in self.shadow_split_ranges:
            if start <= sample_id < end:
                return split_name
        return "unassigned"

    @staticmethod
    def _per_sample_mse(prediction, ground_truth):
        return F.mse_loss(
            prediction, ground_truth, reduction="none"
        ).mean(dim=(1, 2))

    @torch.no_grad()
    def _record_shadow_counterfactual(
        self,
        predictions,
        ground_truth,
        details,
        first_sample_id,
        main_frequency,
        shadow_frequency,
        retrieval_diagnostics=None,
    ):
        """Record forecast-time counterfactuals for one chronological batch."""

        online_delta = details["online_delta"]
        per_sample = {
            name: self._per_sample_mse(prediction, ground_truth)
            for name, prediction in predictions.items()
        }
        per_sample.update(
            {
                "online_direct_delta_shadow": (
                    per_sample["shadow_with_online_mse"]
                    - per_sample["shadow_without_online_mse"]
                ),
                "online_direct_delta_main": (
                    per_sample["main_with_online_mse"]
                    - per_sample["main_without_online_mse"]
                ),
                "frequency_trajectory_delta": (
                    per_sample["main_without_online_mse"]
                    - per_sample["shadow_without_online_mse"]
                ),
                "total_delta_vs_shadow": (
                    per_sample["main_with_online_mse"]
                    - per_sample["shadow_without_online_mse"]
                ),
                "online_harmful_shadow": (
                    per_sample["shadow_with_online_mse"]
                    > per_sample["shadow_without_online_mse"]
                ).float(),
                "online_harmful_main": (
                    per_sample["main_with_online_mse"]
                    > per_sample["main_without_online_mse"]
                ).float(),
                "online_gate_mean": details["online_gate"].mean(dim=1),
                "online_delta_rms": online_delta.square().mean(
                    dim=(1, 2)
                ).sqrt(),
                "main_frequency_rms": main_frequency.square().mean(
                    dim=(1, 2)
                ).sqrt(),
                "shadow_frequency_rms": shadow_frequency.square().mean(
                    dim=(1, 2)
                ).sqrt(),
            }
        )
        if retrieval_diagnostics:
            per_sample.update(retrieval_diagnostics)

        batch_summary = {
            "first_sample_id": int(first_sample_id),
            "last_sample_id": int(
                first_sample_id + ground_truth.shape[0] - 1
            ),
            "n_samples": int(ground_truth.shape[0]),
            "online_count": self.cali.out_cali.online_count,
        }
        for name, values in per_sample.items():
            batch_summary[name] = float(values.mean().item())
        self.shadow_batches.append(batch_summary)

        for offset in range(ground_truth.shape[0]):
            sample_id = first_sample_id + offset
            split_name = self._shadow_split_name(sample_id)
            if split_name not in self.shadow_metric_sums:
                self.shadow_metric_sums[split_name] = {"n_samples": 0}
            for group_name in (split_name, "overall"):
                totals = self.shadow_metric_sums[group_name]
                totals["n_samples"] += 1
                for name, values in per_sample.items():
                    totals[name] = totals.get(name, 0.0) + float(
                        values[offset].item()
                    )

    @torch.no_grad()
    def _shadow_source_delta(self, y_base, enc_history):
        query = self.cali.out_cali._get_query(enc_history, y_base)
        return self.cali.out_cali._source_delta(query)

    @torch.no_grad()
    def _single_prototype_diagnostics(self, y_base, details):
        """Return gated single-slot corrections and query routing statistics."""

        online_keys, online_values, valid_slots = (
            self.cali.out_cali.make_online_bank()
        )
        batch_size, horizon, n_var = y_base.shape
        if online_keys.shape[1] == 0:
            return {
                "hard_delta": y_base.new_zeros(batch_size, horizon, n_var),
                "candidate_deltas": y_base.new_zeros(
                    batch_size, 0, horizon, n_var
                ),
                "hard_indices": torch.full(
                    (batch_size, n_var),
                    -1,
                    dtype=torch.long,
                    device=y_base.device,
                ),
                "softmax_top1_weight": y_base.new_zeros(batch_size),
                "softmax_effective_prototypes": y_base.new_zeros(batch_size),
                "utility_routing_labels": details.get(
                    "online_routing_labels",
                    torch.full(
                        (batch_size, n_var),
                        -1,
                        dtype=torch.long,
                        device=y_base.device,
                    ),
                ),
                "utility_routing_used": details.get(
                    "online_routing_used",
                    torch.zeros(
                        batch_size, n_var, dtype=torch.bool, device=y_base.device
                    ),
                ),
                "online_slots": valid_slots,
            }

        similarity = torch.einsum(
            "bvd,vnd->bvn", details["query"], online_keys
        )
        weights = F.softmax(
            self.cali.out_cali.temperature * similarity, dim=-1
        )
        hard_indices = similarity.argmax(dim=-1)
        safe_prediction = y_base + details["source_delta"]
        safe_norm = safe_prediction.square().mean(dim=1).sqrt()
        value_norm = online_values.square().mean(dim=-1).sqrt()
        eps = torch.finfo(online_values.dtype).eps
        similarity_factor = F.relu(similarity).square()
        norm_factor = safe_norm.unsqueeze(-1) / (
            safe_norm.unsqueeze(-1) + value_norm.unsqueeze(0) + eps
        )
        gate = similarity_factor * norm_factor
        candidate_deltas_bvnh = (
            gate.unsqueeze(-1) * online_values.unsqueeze(0)
        )
        gather_index = hard_indices.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, 1, horizon
        )
        hard_delta = candidate_deltas_bvnh.gather(
            dim=2, index=gather_index
        ).squeeze(2).permute(0, 2, 1)
        entropy = -(
            weights * weights.clamp_min(1e-12).log()
        ).sum(dim=-1)
        return {
            "hard_delta": hard_delta,
            "candidate_deltas": candidate_deltas_bvnh.permute(0, 2, 3, 1),
            "hard_indices": hard_indices,
            "softmax_top1_weight": weights.max(dim=-1).values.mean(dim=-1),
            "softmax_effective_prototypes": entropy.exp().mean(dim=-1),
            "utility_routing_labels": details.get(
                "online_routing_labels",
                torch.full(
                    (batch_size, n_var),
                    -1,
                    dtype=torch.long,
                    device=y_base.device,
                ),
            ),
            "utility_routing_used": details.get(
                "online_routing_used",
                torch.zeros(
                    batch_size, n_var, dtype=torch.bool, device=y_base.device
                ),
            ),
            "online_slots": valid_slots,
        }

    @torch.no_grad()
    @torch.no_grad()
    def _build_sample_oracle_diagnostics(
        self,
        predictions,
        ground_truth,
        details,
        single_prototype,
        first_sample_id,
    ):
        """Build sample-level single-prototype oracle diagnostics.

        The formal forward is not changed.  Each candidate uses the same
        source and frequency prediction as the current forward, and only its
        online correction is swapped in for a shadow loss calculation.
        Prototype ids are one-based; id 0 denotes the online-off action.
        """

        base_prediction = predictions["main_without_online_mse"]
        current_prediction = predictions["main_with_online_mse"]
        off_loss = self._per_sample_mse(base_prediction, ground_truth)
        current_loss = self._per_sample_mse(current_prediction, ground_truth)
        candidate_deltas = single_prototype["candidate_deltas"]
        batch_size, n_prototypes = candidate_deltas.shape[:2]
        online_keys, _, valid_slots = self.cali.out_cali.make_online_bank()

        if n_prototypes == 0:
            oracle_loss = off_loss
            oracle_local = torch.zeros(
                batch_size, dtype=torch.long, device=ground_truth.device
            )
            current_top_local = oracle_local.clone()
            current_top_similarity = torch.zeros_like(off_loss)
            current_top_loss = off_loss
            oracle_similarity = [None] * batch_size
            candidate_losses = [[] for _ in range(batch_size)]
            candidate_similarities = [[] for _ in range(batch_size)]
        else:
            candidate_prediction = (
                base_prediction.unsqueeze(1) + candidate_deltas
            )
            candidate_loss_matrix = (
                candidate_prediction - ground_truth.unsqueeze(1)
            ).square().mean(dim=(2, 3))
            all_loss_matrix = torch.cat(
                [off_loss.unsqueeze(1), candidate_loss_matrix], dim=1
            )
            oracle_loss, oracle_local = all_loss_matrix.min(dim=1)
            similarity = torch.einsum(
                "bvd,vnd->bvn", details["query"], online_keys
            )
            mean_similarity = similarity.mean(dim=1)
            current_top_local = mean_similarity.argmax(dim=1)
            current_top_similarity = mean_similarity.gather(
                1, current_top_local.unsqueeze(1)
            ).squeeze(1)
            current_top_loss = candidate_loss_matrix.gather(
                1, current_top_local.unsqueeze(1)
            ).squeeze(1)
            candidate_losses = [
                [float(value) for value in row.detach().cpu().tolist()]
                for row in candidate_loss_matrix
            ]
            candidate_similarities = [
                [float(value) for value in row.detach().cpu().tolist()]
                for row in mean_similarity
            ]
            oracle_proto_local = (oracle_local - 1).clamp(
                min=0, max=n_prototypes - 1
            )
            oracle_similarity_tensor = mean_similarity.gather(
                1, oracle_proto_local.unsqueeze(1)
            ).squeeze(1)
            oracle_similarity = [
                None if int(local.item()) == 0 else float(
                    oracle_similarity_tensor[index].item()
                )
                for index, local in enumerate(oracle_local)
            ]

        rows = []
        for index in range(batch_size):
            oracle_local_id = int(oracle_local[index].item())
            if n_prototypes == 0 or oracle_local_id == 0:
                oracle_id = 0
            else:
                oracle_id = int(valid_slots[oracle_local_id - 1].item()) + 1
            if n_prototypes == 0:
                current_top_id = 0
            else:
                current_top_id = int(
                    valid_slots[int(current_top_local[index].item())].item()
                ) + 1
            rows.append(
                {
                    "sample_idx": int(first_sample_id + index),
                    "online_count": int(n_prototypes),
                    "l_off": float(off_loss[index].item()),
                    "l_current": float(current_loss[index].item()),
                    "l_current_top1": float(current_top_loss[index].item()),
                    "l_oracle": float(oracle_loss[index].item()),
                    "oracle_id": oracle_id,
                    "current_top1_id": current_top_id,
                    "current_top1_similarity": (
                        float(current_top_similarity[index].item())
                        if n_prototypes
                        else None
                    ),
                    "oracle_similarity": oracle_similarity[index],
                    "oracle_gain": float(
                        (off_loss[index] - oracle_loss[index]).item()
                    ),
                    "current_gain": float(
                        (off_loss[index] - current_loss[index]).item()
                    ),
                    "candidate_losses": candidate_losses[index],
                    "candidate_similarities": candidate_similarities[index],
                }
            )
        return rows

    def _build_retrieval_counterfactuals(
        self,
        predictions,
        ground_truth,
        single_prototype,
    ):
        """Add hard and label-oracle retrieval predictions and diagnostics."""

        shadow_baseline = predictions["shadow_without_online_mse"]
        hard_prediction = shadow_baseline + single_prototype["hard_delta"]
        predictions["shadow_hard_top1_mse"] = hard_prediction
        candidate_deltas = single_prototype["candidate_deltas"]
        batch_size, n_candidates, horizon, n_var = candidate_deltas.shape
        if n_candidates == 0:
            predictions["shadow_oracle_forced_mse"] = shadow_baseline.clone()
            predictions["shadow_oracle_abstain_mse"] = shadow_baseline.clone()
            return {
                "hard_direct_delta_shadow": shadow_baseline.new_zeros(
                    batch_size
                ),
                "oracle_forced_delta_shadow": shadow_baseline.new_zeros(
                    batch_size
                ),
                "oracle_abstain_delta_shadow": shadow_baseline.new_zeros(
                    batch_size
                ),
                "softmax_minus_hard_mse": shadow_baseline.new_zeros(batch_size),
                "hard_top1_match_oracle": shadow_baseline.new_zeros(batch_size),
                "oracle_abstain_use_fraction": shadow_baseline.new_zeros(
                    batch_size
                ),
                "softmax_top1_weight": single_prototype[
                    "softmax_top1_weight"
                ],
                "softmax_effective_prototypes": single_prototype[
                    "softmax_effective_prototypes"
                ],
                "utility_route_match_oracle": shadow_baseline.new_zeros(
                    batch_size
                ),
                "utility_route_use_fraction": shadow_baseline.new_zeros(
                    batch_size
                ),
                "utility_route_used_fraction": shadow_baseline.new_zeros(
                    batch_size
                ),
            }

        candidate_predictions = (
            shadow_baseline.unsqueeze(1) + candidate_deltas
        )
        candidate_mse_by_var = (
            candidate_predictions - ground_truth.unsqueeze(1)
        ).square().mean(dim=2)
        oracle_mse_by_var, oracle_indices = candidate_mse_by_var.min(dim=1)
        candidate_deltas_bvnh = candidate_deltas.permute(0, 3, 1, 2)
        gather_index = oracle_indices.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, 1, horizon
        )
        oracle_delta = candidate_deltas_bvnh.gather(
            dim=2, index=gather_index
        ).squeeze(2).permute(0, 2, 1)
        oracle_forced_prediction = shadow_baseline + oracle_delta
        baseline_mse_by_var = (
            shadow_baseline - ground_truth
        ).square().mean(dim=1)
        oracle_use = oracle_mse_by_var < baseline_mse_by_var
        oracle_abstain_prediction = shadow_baseline + (
            oracle_delta * oracle_use.unsqueeze(1)
        )
        predictions["shadow_oracle_forced_mse"] = oracle_forced_prediction
        predictions["shadow_oracle_abstain_mse"] = oracle_abstain_prediction

        baseline_mse = self._per_sample_mse(shadow_baseline, ground_truth)
        hard_mse = self._per_sample_mse(hard_prediction, ground_truth)
        forced_mse = self._per_sample_mse(
            oracle_forced_prediction, ground_truth
        )
        abstain_mse = self._per_sample_mse(
            oracle_abstain_prediction, ground_truth
        )
        softmax_mse = self._per_sample_mse(
            predictions["shadow_with_online_mse"], ground_truth
        )
        utility_labels = single_prototype["utility_routing_labels"]
        utility_used = single_prototype["utility_routing_used"]
        online_slots = single_prototype["online_slots"].to(
            device=utility_labels.device
        )
        oracle_slot_ids = online_slots[oracle_indices]
        oracle_action = torch.where(
            oracle_use, oracle_slot_ids, torch.full_like(oracle_slot_ids, -1)
        )
        utility_match = (
            (utility_labels == oracle_action) & utility_used
        ).float().mean(dim=1)
        utility_use = (
            utility_labels.ge(0) & utility_used
        ).float().mean(dim=1)
        utility_used_fraction = utility_used.float().mean(dim=1)
        return {
            "hard_direct_delta_shadow": hard_mse - baseline_mse,
            "oracle_forced_delta_shadow": forced_mse - baseline_mse,
            "oracle_abstain_delta_shadow": abstain_mse - baseline_mse,
            "softmax_minus_hard_mse": softmax_mse - hard_mse,
            "hard_top1_match_oracle": (
                single_prototype["hard_indices"] == oracle_indices
            ).float().mean(dim=1),
            "oracle_abstain_use_fraction": oracle_use.float().mean(dim=1),
            "softmax_top1_weight": single_prototype["softmax_top1_weight"],
            "softmax_effective_prototypes": single_prototype[
                "softmax_effective_prototypes"
            ],
            "utility_route_match_oracle": utility_match,
            "utility_route_use_fraction": utility_use,
            "utility_route_used_fraction": utility_used_fraction,
        }

    def _rebase_candidate_frequency(
        self,
        *,
        candidate_key,
        candidate_value,
        replay,
        recent_records,
        baseline_loss,
    ):
        """Optimize a temporary frequency branch after adding a candidate.

        The formal adapter and online bank are changed only when the complete
        shadow system improves the existing replay loss.
        """
        if not recent_records or any(
            record.enc_history is None for record in recent_records
        ):
            return {
                "accepted": False,
                "rebase_attempted": False,
                "rebase_reject_reason": "missing_encoder_history",
                "replay_old_mse": float(baseline_loss),
                "replay_new_mse": float("inf"),
            }

        shadow = deepcopy(self.cali.out_cali)
        shadow.online_mode = True
        shadow.commit_candidate(candidate_key, candidate_value, sample_id=-1)
        shadow.requires_grad_(False)
        shadow_params = shadow.get_optim_params()
        for parameter in shadow_params:
            parameter.requires_grad_(True)
        shadow_optimizer = torch.optim.Adam(
            shadow_params,
            lr=self.cfg.TTA.DUAL.COBA_ONLINE_LR,
            weight_decay=self.cfg.SOLVER.WEIGHT_DECAY,
        )

        device = self.cali.out_cali.static_keys.device
        enc_history = torch.stack(
            [record.enc_history for record in recent_records]
        ).to(device)
        y_base = torch.stack([record.y_base for record in recent_records]).to(device)
        y_gt = torch.stack([record.y_gt for record in recent_records]).to(device)
        with torch.no_grad():
            before_prediction = shadow(y_base, enc_history)
            before_gt_mse = float(F.mse_loss(before_prediction, y_gt).item())

        with torch.enable_grad():
            for _ in range(max(1, int(self.cfg.TTA.DUAL.STEPS))):
                shadow_optimizer.zero_grad(set_to_none=True)
                prediction = shadow(y_base, enc_history)
                loss = F.mse_loss(prediction, y_gt)
                loss.backward()
                shadow_optimizer.step()

        with torch.no_grad():
            after_prediction = shadow(y_base, enc_history)
            after_gt_mse = float(F.mse_loss(after_prediction, y_gt).item())
            replay_new_mse = self.tpa_memory._replay_loss_with_adapter(
                replay, shadow
            )

        accepted = bool(replay_new_mse < float(baseline_loss))
        result = {
            "accepted": accepted,
            "rebase_attempted": True,
            "rebase_before_gt_mse": before_gt_mse,
            "rebase_after_gt_mse": after_gt_mse,
            "replay_old_mse": float(baseline_loss),
            "replay_new_mse": float(replay_new_mse),
            "joint_replay_gain": float(baseline_loss - replay_new_mse),
            "rebase_steps": max(1, int(self.cfg.TTA.DUAL.STEPS)),
            "rebase_lr": float(self.cfg.TTA.DUAL.COBA_ONLINE_LR),
        }
        if accepted:
            with torch.no_grad():
                main_params = self.cali.out_cali.get_optim_params()
                for main_parameter, shadow_parameter in zip(
                    main_params, shadow_params
                ):
                    main_parameter.copy_(shadow_parameter)
        return result

    def _rebase_online_values_frequency(
        self,
        *,
        updated_values,
        updated_keys=None,
        replay,
        recent_records,
        baseline_loss,
    ):
        """Rebase a shadow frequency adapter for already fixed online values."""
        if not recent_records or any(
            record.enc_history is None for record in recent_records
        ):
            return {
                "accepted": False,
                "rebase_attempted": False,
                "rebase_reject_reason": "missing_encoder_history",
                "replay_old_mse": float(baseline_loss),
                "replay_new_mse": float("inf"),
            }

        shadow = deepcopy(self.cali.out_cali)
        shadow.online_mode = True
        with torch.no_grad():
            if updated_keys is not None:
                shadow.online_keys.copy_(
                    updated_keys.to(shadow.online_keys.device)
                )
            shadow.online_values.copy_(
                updated_values.to(shadow.online_values.device)
            )
        shadow.requires_grad_(False)
        shadow_params = shadow.get_optim_params()
        for parameter in shadow_params:
            parameter.requires_grad_(True)
        shadow_optimizer = torch.optim.Adam(
            shadow_params,
            lr=self.cfg.TTA.DUAL.COBA_ONLINE_LR,
            weight_decay=self.cfg.SOLVER.WEIGHT_DECAY,
        )

        device = self.cali.out_cali.static_keys.device
        enc_history = torch.stack(
            [record.enc_history for record in recent_records]
        ).to(device)
        y_base = torch.stack([record.y_base for record in recent_records]).to(device)
        y_gt = torch.stack([record.y_gt for record in recent_records]).to(device)
        with torch.no_grad():
            before_prediction = shadow(y_base, enc_history)
            before_gt_mse = float(F.mse_loss(before_prediction, y_gt).item())

        with torch.enable_grad():
            for _ in range(max(1, int(self.cfg.TTA.DUAL.STEPS))):
                shadow_optimizer.zero_grad(set_to_none=True)
                prediction = shadow(y_base, enc_history)
                loss = F.mse_loss(prediction, y_gt)
                loss.backward()
                shadow_optimizer.step()

        with torch.no_grad():
            after_prediction = shadow(y_base, enc_history)
            after_gt_mse = float(F.mse_loss(after_prediction, y_gt).item())
            replay_new_mse = self.tpa_memory._replay_loss_with_adapter(
                replay, shadow
            )

        accepted = bool(replay_new_mse < float(baseline_loss))
        result = {
            "accepted": accepted,
            "rebase_attempted": True,
            "rebase_before_gt_mse": before_gt_mse,
            "rebase_after_gt_mse": after_gt_mse,
            "replay_old_mse": float(baseline_loss),
            "replay_new_mse": float(replay_new_mse),
            "joint_replay_gain": float(baseline_loss - replay_new_mse),
            "rebase_steps": max(1, int(self.cfg.TTA.DUAL.STEPS)),
            "rebase_lr": float(self.cfg.TTA.DUAL.COBA_ONLINE_LR),
        }
        if accepted:
            with torch.no_grad():
                main_params = self.cali.out_cali.get_optim_params()
                for main_parameter, shadow_parameter in zip(
                    main_params, shadow_params
                ):
                    main_parameter.copy_(shadow_parameter)
        return result

    def _update_shadow_frequency(
        self,
        y_base,
        ground_truth,
        enc_history,
        partial_period=None,
    ):
        with torch.no_grad():
            source_delta = self._shadow_source_delta(y_base, enc_history)
        prediction = (
            y_base
            + source_delta
            + self.shadow_frequency_adapter._frequency_delta(
                enc_history, y_base
            )
        )
        if partial_period is not None:
            prediction = prediction[0, :partial_period]
            ground_truth = ground_truth[0, :partial_period]
        loss = F.mse_loss(prediction, ground_truth)
        self.shadow_optimizer.zero_grad()
        loss.backward()
        self.shadow_optimizer.step()

    def _shadow_report(self):
        metrics = {}
        for split_name, totals in self.shadow_metric_sums.items():
            count = totals["n_samples"]
            metrics[split_name] = {"n_samples": count}
            if count:
                for name, value in totals.items():
                    if name != "n_samples":
                        metrics[split_name][name] = value / count

        parameter_names = (
            "online_freq_r",
            "online_freq_i",
            "online_bias_r",
            "online_bias_i",
            "tafas_gating",
        )
        main_parameters = torch.cat(
            [
                getattr(self.cali.out_cali, name).detach().float().flatten()
                for name in parameter_names
            ]
        )
        shadow_parameters = torch.cat(
            [
                getattr(self.shadow_frequency_adapter, name)
                .detach()
                .float()
                .flatten()
                for name in parameter_names
            ]
        )
        difference = main_parameters - shadow_parameters
        parameter_diagnostics = {
            "relative_l2": float(
                difference.norm()
                / shadow_parameters.norm().clamp_min(1e-12)
            ),
            "cosine": float(
                F.cosine_similarity(
                    main_parameters, shadow_parameters, dim=0
                ).item()
            ),
            "main_frequency_gate": torch.tanh(
                self.cali.out_cali.tafas_gating.detach()
            ).cpu().tolist(),
            "shadow_frequency_gate": torch.tanh(
                self.shadow_frequency_adapter.tafas_gating.detach()
            ).cpu().tolist(),
        }
        return {
            "semantics": "forecast_time_dual_frequency_counterfactual_v2",
            "metrics": metrics,
            "parameter_diagnostics": parameter_diagnostics,
            "batches": self.shadow_batches,
        }

    def _online_loss(self, prediction, ground_truth):
        if isinstance(self.loss_fn, CoBA_Loss):
            return self.loss_fn(
                prediction,
                ground_truth,
                bases=self.cali.out_cali.static_keys,
            )
        return self.loss_fn(prediction, ground_truth)

    @staticmethod
    def _query_quantiles(values):
        values = values.float()
        return {
            "mean": float(values.mean().item()),
            "std": float(values.std(unbiased=False).item()),
            "p10": float(torch.quantile(values, 0.10).item()),
            "p50": float(torch.quantile(values, 0.50).item()),
            "p90": float(torch.quantile(values, 0.90).item()),
        }

    def _summarize_query_group(self, observations):
        if not observations:
            return {"n_samples": 0}
        query = torch.cat(observations, dim=0).float()
        source_keys = F.normalize(
            self.cali.out_cali.static_keys.detach().float().cpu(),
            p=2,
            dim=-1,
        )
        similarity = torch.einsum("bvd,vnd->bvn", query, source_keys)
        weights = F.softmax(
            float(self.cali.out_cali.temperature) * similarity,
            dim=-1,
        )
        n_source = similarity.shape[-1]
        specificity = (
            (n_source * weights.max(dim=-1).values - 1.0)
            / max(n_source - 1.0, 1.0)
        ).clamp(0.0, 1.0)
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
        mean_query = query.mean(dim=0)
        centered = query - mean_query.unsqueeze(0)
        covariance_rank = []
        for variable in range(query.shape[1]):
            cov = centered[:, variable].T @ centered[:, variable]
            cov = cov / max(query.shape[0] - 1, 1)
            eigenvalues = torch.linalg.eigvalsh(cov).clamp_min(0.0)
            probability = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
            covariance_rank.append(
                float(
                    torch.exp(
                        -(probability * probability.clamp_min(1e-12).log()).sum()
                    ).item()
                )
            )
        return {
            "n_samples": int(query.shape[0]),
            "mean": mean_query.tolist(),
            "std": query.std(dim=0, unbiased=False).tolist(),
            "covariance_effective_rank": covariance_rank,
            "max_source_similarity": [
                self._query_quantiles(similarity.max(dim=-1).values[:, v])
                for v in range(query.shape[1])
            ],
            "weighted_source_similarity": [
                self._query_quantiles(
                    (weights * similarity).sum(dim=-1)[:, v]
                )
                for v in range(query.shape[1])
            ],
            "source_specificity": [
                self._query_quantiles(specificity[:, v])
                for v in range(query.shape[1])
            ],
            "effective_source_prototypes": [
                self._query_quantiles(entropy[:, v].exp())
                for v in range(query.shape[1])
            ],
        }

    def _query_diagnostics_report(self):
        source = self._summarize_query_group(self.query_source_observations)
        target = self._summarize_query_group(self.query_target_observations)
        report = {"source": source, "target": target}
        if source.get("n_samples", 0) and target.get("n_samples", 0):
            source_mean = torch.tensor(source["mean"])
            target_mean = torch.tensor(target["mean"])
            report["source_target_mean_cosine"] = F.cosine_similarity(
                source_mean, target_mean, dim=-1
            ).tolist()
            report["source_target_mean_l2"] = (
                (source_mean - target_mean).square().sum(dim=-1).sqrt().tolist()
            )
            report["source_target_std_l2"] = (
                torch.tensor(source["std"])
                - torch.tensor(target["std"])
            ).square().sum(dim=-1).sqrt().tolist()
        return report

    def _record_static_counterfactual(
        self, y_base, details, ground_truth, first_sample_id
    ):
        raw_prediction = y_base + details["source_delta_raw"]
        gated_prediction = y_base + details["source_delta"]
        self.static_counterfactual_batches.append(
            {
                "first_sample_id": int(first_sample_id),
                "base_mse": self._per_sample_mse(y_base, ground_truth)
                .detach()
                .cpu(),
                "source_mse": self._per_sample_mse(raw_prediction, ground_truth)
                .detach()
                .cpu(),
                "gated_source_mse": self._per_sample_mse(
                    gated_prediction, ground_truth
                )
                .detach()
                .cpu(),
                "source_gate": details["source_gate"].mean(dim=-1)
                .detach()
                .cpu(),
                "source_similarity": details["source_similarity"].mean(dim=-1)
                .detach()
                .cpu(),
                "source_specificity": details[
                    "source_specificity_factor"
                ].mean(dim=-1)
                .detach()
                .cpu(),
            }
        )

    def _static_counterfactual_report(self):
        if not self.static_counterfactual_batches:
            return {}
        names = (
            "base_mse",
            "source_mse",
            "gated_source_mse",
            "source_gate",
            "source_similarity",
            "source_specificity",
        )
        values = {
            name: torch.cat(
                [batch[name] for batch in self.static_counterfactual_batches]
            )
            for name in names
        }
        split_lengths = getattr(self.test_loader.dataset, "split_lengths", None)
        if not split_lengths:
            split_lengths = {"test": int(values["base_mse"].shape[0])}
        report = {}
        start = 0
        for split_name, length in split_lengths.items():
            end = start + int(length)
            report[split_name] = {
                "n_samples": int(length),
                **{
                    name: float(values[name][start:end].mean().item())
                    for name in names
                },
            }
            start = end
        report["overall"] = {
            "n_samples": int(values["base_mse"].shape[0]),
            **{
                name: float(values[name].mean().item()) for name in names
            },
        }
        return report

    def _adapt_with_full_ground_truth_if_available(self):
        if self.static_source_mode != "none":
            while (
                self.pred_step_end_dict
                and self.cur_step
                >= self.pred_step_end_dict[min(self.pred_step_end_dict.keys())]
            ):
                batch_idx_available = min(self.pred_step_end_dict.keys())
                self.inputs_dict.pop(batch_idx_available)
                self.pred_step_end_dict.pop(batch_idx_available)
            return
        while (
            self.pred_step_end_dict
            and self.cur_step
            >= self.pred_step_end_dict[min(self.pred_step_end_dict.keys())]
        ):
            batch_idx_available = min(self.pred_step_end_dict.keys())
            inputs_history = self.inputs_dict.pop(batch_idx_available)
            enc_history = prepare_inputs(inputs_history)[0]

            legacy_order = self.tpa_memory.distill_mode in {
                "legacy_mean",
                "legacy_optimized_mean",
                "legacy_separate_mean",
                "legacy_label_mean",
                "distill_only",
                "distill_rebase",
            }
            update = None
            if not legacy_order:
                # Stable paths admit source-relative knowledge before the
                # frequency adapter changes.
                self._switch_model_to_eval()
                with torch.no_grad():
                    y_base, ground_truth = forecast(
                        self.cfg,
                        inputs_history,
                        self.model,
                        self.norm_module,
                    )
                    _, details = self.cali.out_cali.forward_with_details(
                        y_base, enc_history
                    )
                    if self.cfg.TTA.TPA.BANK_MODE == "source_online":
                        update = self.tpa_memory.process_delayed_batch(
                            query=details["query"],
                            y_base=y_base,
                            y_gt=ground_truth,
                            source_delta=details["source_delta"],
                            frequency_delta=details["frequency_delta"],
                        )

            # Keep the original online-adapter learning rate and optimizer.
            # When a prototype was accepted above, this step immediately
            # adapts the frequency branch to the updated additive memory.
            for _ in range(self.cfg.TTA.DUAL.STEPS):
                self.n_adapt += 1
                self._switch_model_to_train()
                with torch.no_grad():
                    y_base, ground_truth = forecast(
                        self.cfg,
                        inputs_history,
                        self.model,
                        self.norm_module,
                    )
                y_final = self.cali.output_calibration(y_base, enc_history)
                loss = self._online_loss(y_final, ground_truth)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.tpa_memory.observe_adapter_update()
                if self.shadow_frequency_enabled:
                    self._update_shadow_frequency(
                        y_base=y_base,
                        ground_truth=ground_truth,
                        enc_history=enc_history,
                    )
                self._switch_model_to_eval()

            if legacy_order:
                # Keep the original frequency-first order for a controlled
                # comparison of only the candidate value definition.
                with torch.no_grad():
                    y_base, ground_truth = forecast(
                        self.cfg,
                        inputs_history,
                        self.model,
                        self.norm_module,
                    )
                    y_final, details = (
                        self.cali.out_cali.forward_with_details(
                            y_base, enc_history
                        )
                    )
                    update = self.tpa_memory.process_delayed_batch(
                        query=details["query"],
                        y_base=y_base,
                        y_gt=ground_truth,
                        source_delta=details["source_delta"],
                        frequency_delta=details["frequency_delta"],
                        candidate_delta=(
                            y_final - y_base
                            if self.tpa_memory.distill_mode
                            in {
                                "legacy_mean",
                                "legacy_optimized_mean",
                                "legacy_separate_mean",
                                "distill_only",
                                "distill_rebase",
                            }
                            else None
                        ),
                        enc_history=enc_history,
                        teacher_prediction=(
                            y_final.detach()
                            if self.tpa_memory.distill_mode
                            in {"distill_only", "distill_rebase"}
                            else None
                        ),
                        rebase_callback=(
                            self._rebase_candidate_frequency
                            if self.tpa_memory.distill_mode == "distill_rebase"
                            else self._rebase_online_values_frequency
                            if self.tpa_memory.online_value_training
                            in {"recent_only", "recent_replay", "joint_kv"}
                            else None
                        ),
                    )

            if update is not None:
                message = (
                    "[TPA] candidate={candidate_id} accepted={accepted} "
                    "replay={baseline_replay_mse:.6f}->{best_replay_mse:.6f} "
                    "online={online_count} coherence={distill_coherence:.4f}"
                ).format(**update)
                if "optimization_initial_mse" in update:
                    message += (
                        " opt={optimization_initial_mse:.6f}"
                        "->{optimization_final_mse:.6f}"
                    ).format(**update)
                print(message)
            self.pred_step_end_dict.pop(batch_idx_available)

    def _adapt_with_partial_ground_truth(
        self, inputs, period, batch_size, batch_idx
    ):
        if self.static_source_mode != "none":
            enc_history = prepare_inputs(inputs)[0]
            with torch.no_grad():
                y_base, ground_truth = forecast(
                    self.cfg,
                    inputs,
                    self.model,
                    self.norm_module,
                )
                pred, details = self.cali.out_cali.forward_with_details(
                    y_base, enc_history
                )
            if self.cfg.TTA.TPA.QUERY_DIAGNOSTIC_ENABLED:
                self.query_target_observations.append(
                    details["query"].detach().cpu()
                )
            self._record_static_counterfactual(
                y_base=y_base,
                details=details,
                ground_truth=ground_truth,
                first_sample_id=self.shadow_prediction_next_id,
            )
            self.shadow_prediction_next_id += batch_size
            return pred, ground_truth
        pre_predictions = None
        pre_details = None
        pre_main_frequency = None
        pre_shadow_frequency = None
        diagnostic_ground_truth = None
        y_base = None
        period_pre_record = None
        enc_history = None
        if self.shadow_frequency_enabled:
            enc_history = prepare_inputs(inputs)[0]
            with torch.no_grad():
                y_base, diagnostic_ground_truth = forecast(
                    self.cfg,
                    inputs,
                    self.model,
                    self.norm_module,
                )
                _, pre_details = self.cali.out_cali.forward_with_details(
                    y_base, enc_history
                )
                pre_main_frequency = pre_details["frequency_delta"]
                pre_shadow_frequency = (
                    self.shadow_frequency_adapter._frequency_delta(
                        enc_history, y_base
                    )
                )
                stable_prediction = y_base + pre_details["source_delta"]
                pre_predictions = {
                    "shadow_without_online_mse": (
                        stable_prediction + pre_shadow_frequency
                    ),
                    "shadow_with_online_mse": (
                        stable_prediction
                        + pre_shadow_frequency
                        + pre_details["online_delta"]
                    ),
                    "main_without_online_mse": (
                        stable_prediction + pre_main_frequency
                    ),
                    "main_with_online_mse": (
                        stable_prediction
                        + pre_main_frequency
                        + pre_details["online_delta"]
                    ),
                }
                single_prototype = self._single_prototype_diagnostics(
                    y_base, pre_details
                )
                if self.period_partial_correction_diagnostic_enabled:
                    period_pre_record = self._make_period_partial_pre_record(
                        y_base=y_base,
                        source_delta=pre_details["source_delta"],
                        frequency_delta=pre_shadow_frequency,
                        ground_truth=diagnostic_ground_truth,
                        query=pre_details["query"],
                        period=period,
                        first_sample_id=self.shadow_prediction_next_id,
                    )

        pred, ground_truth = super()._adapt_with_partial_ground_truth(
            inputs, period, batch_size, batch_idx
        )
        if self.shadow_frequency_enabled:
            for _ in range(self.cfg.TTA.DUAL.STEPS):
                with torch.no_grad():
                    shadow_y_base, shadow_ground_truth = forecast(
                        self.cfg,
                        inputs,
                        self.model,
                        self.norm_module,
                    )
                self._update_shadow_frequency(
                    y_base=shadow_y_base,
                    ground_truth=shadow_ground_truth,
                    enc_history=enc_history,
                    partial_period=period,
                )

            with torch.no_grad():
                _, post_details = self.cali.out_cali.forward_with_details(
                    y_base, enc_history
                )
                post_main_frequency = post_details["frequency_delta"]
                post_shadow_frequency = (
                    self.shadow_frequency_adapter._frequency_delta(
                        enc_history, y_base
                    )
                )
                stable_prediction = y_base + post_details["source_delta"]
                post_predictions = {
                    "shadow_without_online_mse": (
                        stable_prediction + post_shadow_frequency
                    ),
                    "shadow_with_online_mse": (
                        stable_prediction
                        + post_shadow_frequency
                        + post_details["online_delta"]
                    ),
                    "main_without_online_mse": (
                        stable_prediction + post_main_frequency
                    ),
                    "main_with_online_mse": (
                        stable_prediction
                        + post_main_frequency
                        + post_details["online_delta"]
                    ),
                }

                predictions = {
                    name: value.clone()
                    for name, value in pre_predictions.items()
                }
                main_frequency = pre_main_frequency.clone()
                shadow_frequency = pre_shadow_frequency.clone()
                if self.cfg.TTA.DUAL.ADJUST_PRED:
                    for sample_index in range(batch_size - 1):
                        horizon_start = period - sample_index
                        for name in predictions:
                            predictions[name][
                                sample_index, horizon_start:
                            ] = post_predictions[name][
                                sample_index, horizon_start:
                            ]
                        main_frequency[
                            sample_index, horizon_start:
                        ] = post_main_frequency[
                            sample_index, horizon_start:
                        ]
                        shadow_frequency[
                            sample_index, horizon_start:
                        ] = post_shadow_frequency[
                            sample_index, horizon_start:
                        ]

                retrieval_diagnostics = (
                    self._build_retrieval_counterfactuals(
                        predictions=predictions,
                        ground_truth=diagnostic_ground_truth,
                        single_prototype=single_prototype,
                    )
                )
                if (
                    self.prototype_representation_diagnostic_enabled
                    or self.observable_state_utility_diagnostic_enabled
                    or self.temporal_correction_persistence_diagnostic_enabled
                    or self.period_partial_correction_diagnostic_enabled
                ):
                    self._collect_prototype_representation_samples(
                        y_base=y_base,
                        source_delta=pre_details["source_delta"],
                        frequency_delta=shadow_frequency,
                        ground_truth=diagnostic_ground_truth,
                        query=pre_details["query"],
                        query_pre=pre_details.get("query_pre"),
                        first_sample_id=self.shadow_prediction_next_id,
                        official_mse=self._per_sample_mse(
                            predictions["shadow_with_online_mse"],
                            diagnostic_ground_truth,
                        ),
                    )
                if self.oracle_memory_diagnostic_enabled:
                    self.oracle_sample_diagnostics.extend(
                        self._build_sample_oracle_diagnostics(
                            predictions=predictions,
                            ground_truth=diagnostic_ground_truth,
                            details=pre_details,
                            single_prototype=single_prototype,
                            first_sample_id=self.shadow_prediction_next_id,
                        )
                    )

                if period_pre_record is not None:
                    self._finalize_period_partial_record(
                        period_pre_record,
                        predictions=predictions,
                        ground_truth=diagnostic_ground_truth,
                    )

                self._record_shadow_counterfactual(
                    predictions=predictions,
                    ground_truth=diagnostic_ground_truth,
                    details=pre_details,
                    first_sample_id=self.shadow_prediction_next_id,
                    main_frequency=main_frequency,
                    shadow_frequency=shadow_frequency,
                    retrieval_diagnostics=retrieval_diagnostics,
                )
                self.shadow_prediction_next_id += batch_size
        return pred, ground_truth

    @torch.no_grad()
    def _make_period_partial_pre_record(
        self,
        y_base,
        source_delta,
        frequency_delta,
        ground_truth,
        query,
        period,
        first_sample_id,
    ):
        """Capture only pre-update quantities for causal period selection.

        This record is shadow-only.  The formal online retrieval and partial
        adapter update continue unchanged; the first P labels are used later
        only to replay a counterfactual selector.
        """
        if self.cali.out_cali.online_count < self.cali.out_cali.n_online:
            return None
        horizon = int(ground_truth.shape[1])
        effective_period = min(max(int(period), 0), horizon)
        safe_prediction = y_base + source_delta
        pre_reference = safe_prediction + frequency_delta
        return {
            "first_sample_id": int(first_sample_id),
            "last_sample_id": int(first_sample_id + ground_truth.shape[0] - 1),
            "period_requested": int(period),
            "period_effective": int(effective_period),
            "pre_correction": (ground_truth - pre_reference)
            .detach()
            .cpu()
            .to(torch.float16)
            .contiguous(),
            "safe_prediction": safe_prediction.detach()
            .cpu()
            .to(torch.float16)
            .contiguous(),
            "query": query.detach().cpu().to(torch.float16).contiguous(),
            "q_current": query[-1].detach()
            .cpu()
            .to(torch.float16)
            .contiguous(),
        }

    @torch.no_grad()
    def _finalize_period_partial_record(
        self, record, predictions, ground_truth
    ):
        """Attach post-update shadow references and formal baseline metrics."""
        post_reference = predictions["shadow_without_online_mse"]
        record["post_correction"] = (ground_truth - post_reference)
        record["post_correction"] = (
            record["post_correction"]
            .detach()
            .cpu()
            .to(torch.float16)
            .contiguous()
        )
        record["off_mse"] = self._per_sample_mse(
            predictions["shadow_without_online_mse"], ground_truth
        ).detach().cpu().float()
        record["current_mse"] = self._per_sample_mse(
            predictions["shadow_with_online_mse"], ground_truth
        ).detach().cpu().float()
        self.period_partial_batches.append(record)

    @torch.no_grad()
    def _period_gated_values(self, queries, safe_prediction, values, keys):
        """Apply the exact current online gate to fixed candidate values."""
        # queries: [B,V,D], safe_prediction: [B,H,V], values: [K,H,V],
        # keys: [K,V,D].  Return [B,K,H,V].
        similarity = torch.einsum("bvd,kvd->bkv", queries, keys)
        raw = values.unsqueeze(0).expand(queries.shape[0], -1, -1, -1)
        if not self.cali.out_cali.online_gate_enabled:
            return raw, similarity, torch.ones_like(similarity)
        safe_norm = safe_prediction.float().square().mean(dim=1).sqrt()
        value_norm = values.float().square().mean(dim=1).sqrt()
        eps = torch.finfo(raw.dtype).eps
        norm_factor = safe_norm.unsqueeze(1) / (
            safe_norm.unsqueeze(1) + value_norm.unsqueeze(0) + eps
        )
        gate = F.relu(similarity).square() * norm_factor
        return raw * gate.unsqueeze(2), similarity, gate

    @torch.no_grad()
    def _period_partial_correction_report(self):
        """Post-hoc causal selection diagnostic using construction-only values.

        No action from this report is fed back to the formal TSTTA run.  The
        construction half fits K=16 additive correction values and per-slot
        query centroids; the future half uses only its first effective period
        labels to select OFF/slot actions.
        """
        if not self.period_partial_batches or not self.prototype_representation_samples:
            return {
                "semantics": "period_aware_partial_correction_selection_v1",
                "status": "no_samples_after_bank_full",
            }
        samples = sorted(
            self.prototype_representation_samples,
            key=lambda item: int(item["sample_idx"]),
        )
        batches = sorted(
            self.period_partial_batches,
            key=lambda item: int(item["first_sample_id"]),
        )
        correction = torch.stack([item["correction"] for item in samples]).float()
        queries = torch.stack([item["query"] for item in samples]).float()
        sample_ids = [int(item["sample_idx"]) for item in samples]
        n_samples = int(correction.shape[0])
        split = n_samples // 2
        if split <= 1 or n_samples - split <= 0:
            return {
                "semantics": "period_aware_partial_correction_selection_v1",
                "status": "insufficient_samples_for_temporal_split",
                "n_samples": n_samples,
            }
        import numpy as np
        from sklearn.cluster import MiniBatchKMeans

        n_prototypes = min(16, split)
        construction_array = correction[:split].reshape(split, -1).numpy().astype(np.float32)
        kmeans = MiniBatchKMeans(
            n_clusters=n_prototypes,
            random_state=0,
            batch_size=min(512, split),
            n_init=1,
            max_iter=20,
        )
        construction_assignment = torch.from_numpy(
            kmeans.fit_predict(construction_array)
        ).long()
        additive_values = torch.from_numpy(
            kmeans.cluster_centers_.astype(np.float32)
        ).reshape(n_prototypes, correction.shape[1], correction.shape[2])
        oracle_labels, _ = self._representation_route_labels(
            None, correction, additive_values
        )
        keys = torch.zeros(
            n_prototypes,
            queries.shape[1],
            queries.shape[2],
            dtype=torch.float32,
        )
        for prototype in range(n_prototypes):
            mask = construction_assignment == prototype
            if bool(mask.any()):
                keys[prototype] = F.normalize(
                    queries[:split][mask].mean(dim=0), p=2, dim=-1
                )
        # Match construction values to the same assignment used for q keys.
        # KMeans labels are the value identity; the route oracle is used only
        # for future full-horizon diagnostics.
        construction_id = sample_ids[split]
        rows = []
        method_names = [
            "partial_only",
            "qtop4_partial",
            "qtop8_partial",
            "qtop16_partial",
        ]
        action_rows = {name: [] for name in method_names}
        batch_meta = []
        for batch in batches:
            first = int(batch["first_sample_id"])
            if first < construction_id:
                continue
            pre_corr = batch["pre_correction"].float()
            post_corr = batch["post_correction"].float()
            safe = batch["safe_prediction"].float()
            q = batch["query"].float()
            q_current = batch["q_current"].float()
            period = min(
                max(int(batch["period_effective"]), 0), int(pre_corr.shape[1])
            )
            if period <= 0:
                continue
            # Partial evidence is exactly sample 0's pre-update observed
            # correction.  No future-horizon labels enter this score.
            c_obs = pre_corr[0, :period]
            raw_scores = (additive_values[:, :period] - c_obs.unsqueeze(0)).square().mean(dim=(1, 2))
            off_score = c_obs.square().mean()
            safe0 = safe[0:1]
            qcur = q_current.unsqueeze(0)
            gated_cur, current_similarity, _ = self._period_gated_values(
                qcur, safe0, additive_values, keys
            )
            gated_scores = (
                gated_cur[0, :, :period] - c_obs.unsqueeze(0)
            ).square().mean(dim=(1, 2))
            partial_scores = gated_scores if self.cali.out_cali.online_gate_enabled else raw_scores
            full_candidates = torch.cat([off_score.view(1), partial_scores])
            all_partial_action = int(full_candidates.argmin().item())
            q_score = current_similarity[0].mean(dim=-1)
            order = torch.argsort(q_score, descending=True)
            actions = {
                "partial_only": all_partial_action,
                "qtop16_partial": all_partial_action,
            }
            candidate_sets = {
                "partial_only": set(range(1, n_prototypes + 1)),
                "qtop16_partial": set(range(1, n_prototypes + 1)),
            }
            for topk, name in ((4, "qtop4_partial"), (8, "qtop8_partial")):
                selected = order[: min(topk, n_prototypes)]
                candidate_scores = torch.cat(
                    [off_score.view(1), partial_scores[selected]]
                )
                local = int(candidate_scores.argmin().item())
                actions[name] = 0 if local == 0 else int(selected[local - 1].item() + 1)
                candidate_sets[name] = set(int(x + 1) for x in selected.tolist())
            # Store one action per batch and retain all sample-level errors.
            batch_meta.append(
                {
                    "first_sample_id": first,
                    "last_sample_id": int(batch["last_sample_id"]),
                    "period_requested": int(batch["period_requested"]),
                    "period_effective": period,
                    "partial_off_score": float(off_score.item()),
                    "partial_raw_best_score": float(raw_scores.min().item()),
                    "partial_gated_best_score": float(gated_scores.min().item()),
                    "q_current_mean_similarity": float(q_score.mean().item()),
                    "q_top4_slots": [int(x + 1) for x in order[: min(4, n_prototypes)].tolist()],
                    "actions": actions,
                }
            )
            gated_all, _, _ = self._period_gated_values(
                q, safe, additive_values, keys
            )
            sample_count = int(post_corr.shape[0])
            for offset in range(sample_count):
                # Full-horizon oracle is a diagnostic upper bound: OFF versus
                # raw additive values, selected independently per sample.
                off_loss = post_corr[offset].square().mean()
                full_loss = (
                    post_corr[offset].unsqueeze(0) - additive_values
                ).square().mean(dim=(1, 2))
                oracle_scores = torch.cat([off_loss.view(1), full_loss])
                oracle_action = int(oracle_scores.argmin().item())
                row = {
                    "sample_idx": first + offset,
                    "first_sample_id": first,
                    "period_requested": int(batch["period_requested"]),
                    "period_effective": period,
                    "oracle_action": oracle_action,
                    "off_mse": float(batch["off_mse"][offset].item()),
                    "current_q_mse": float(batch["current_mse"][offset].item()),
                    "oracle_mse": float(oracle_scores.min().item()),
                }
                for name, action in actions.items():
                    row[f"{name}_action"] = int(action)
                    if action == 0:
                        pre_selected = pre_corr[offset].square().mean()
                        post_selected = off_loss
                    else:
                        delta = gated_all[offset, action - 1]
                        pre_selected = (pre_corr[offset] - delta).square().mean()
                        post_selected = (post_corr[offset] - delta).square().mean()
                    row[f"{name}_pre_mse"] = float(pre_selected.item())
                    row[f"{name}_post_mse"] = float(post_selected.item())
                    row[f"{name}_used"] = bool(action > 0)
                    row[f"{name}_harmful"] = bool(action > 0 and post_selected > off_loss)
                    row[f"{name}_positive"] = bool(action > 0 and post_selected < off_loss)
                    if action > 0:
                        row[f"{name}_oracle_match"] = bool(action == oracle_action)
                    else:
                        row[f"{name}_oracle_match"] = bool(oracle_action == 0)
                    row[f"{name}_topk_contains_oracle"] = bool(
                        oracle_action == 0 or oracle_action in candidate_sets[name]
                    )
                rows.append(row)
        if not rows:
            return {
                "semantics": "period_aware_partial_correction_selection_v1",
                "status": "no_future_batches_after_construction_split",
            }

        def metric(name, field):
            vals = [float(row[field]) for row in rows]
            return float(np.mean(vals)) if vals else None

        method_summary = []
        for name in ["off", "current_q", "oracle"] + method_names:
            if name == "off":
                mse = metric(name, "off_mse")
                method_summary.append({"method": name, "mse": mse})
                continue
            if name == "current_q":
                method_summary.append({"method": name, "mse": metric(name, "current_q_mse")})
                continue
            if name == "oracle":
                method_summary.append({"method": name, "mse": metric(name, "oracle_mse")})
                continue
            post = metric(name, f"{name}_post_mse")
            pre = metric(name, f"{name}_pre_mse")
            used = np.asarray([row[f"{name}_used"] for row in rows], dtype=bool)
            harmful = np.asarray([row[f"{name}_harmful"] for row in rows], dtype=bool)
            positive = np.asarray([row[f"{name}_positive"] for row in rows], dtype=bool)
            matches = np.asarray([row[f"{name}_oracle_match"] for row in rows], dtype=bool)
            contains = np.asarray([row[f"{name}_topk_contains_oracle"] for row in rows], dtype=bool)
            method_summary.append({
                "method": name,
                "mse": post,
                "mse_partial_select_pre_adapter": pre,
                "mse_partial_select_post_adapter": post,
                "gain_vs_off": metric(name, "off_mse") - post,
                "on_ratio": float(used.mean()),
                "positive_use_precision": float(positive[used].mean()) if used.any() else None,
                "harmful_use_rate": float(harmful[used].mean()) if used.any() else None,
                "partial_to_oracle_top1_match": float(matches.mean()),
                "oracle_in_topk": float(contains.mean()),
                "mean_selected_action": float(np.mean([row[f"{name}_action"] for row in rows])),
            })
        off_mse = next(item["mse"] for item in method_summary if item["method"] == "off")
        oracle_mse = next(item["mse"] for item in method_summary if item["method"] == "oracle")
        for item in method_summary:
            if item["method"] not in {"off", "oracle"}:
                denom = off_mse - oracle_mse
                item["oracle_gain"] = off_mse - oracle_mse
                item["gain_recovery"] = (off_mse - item["mse"]) / denom if abs(denom) > 1e-12 else None
        by_period = []
        for period in sorted({int(row["period_effective"]) for row in rows}):
            subset = [row for row in rows if int(row["period_effective"]) == period]
            for name in method_names:
                used = np.asarray([row[f"{name}_used"] for row in subset], dtype=bool)
                harmful = np.asarray([row[f"{name}_harmful"] for row in subset], dtype=bool)
                by_period.append({
                    "period_effective": period,
                    "method": name,
                    "n_samples": len(subset),
                    "mse_off": float(np.mean([row["off_mse"] for row in subset])),
                    "mse_post": float(np.mean([row[f"{name}_post_mse"] for row in subset])),
                    "gain_vs_off": float(np.mean([row["off_mse"] - row[f"{name}_post_mse"] for row in subset])),
                    "on_ratio": float(used.mean()),
                    "harmful_use_rate": float(harmful[used].mean()) if used.any() else None,
                })
        period_values = [int(item["period_effective"]) for item in batch_meta]
        period_statistics = {
            "n_batches": len(period_values),
            "mean": float(np.mean(period_values)) if period_values else None,
            "median": float(np.median(period_values)) if period_values else None,
            "min": int(min(period_values)) if period_values else None,
            "max": int(max(period_values)) if period_values else None,
        }
        return {
            "semantics": "period_aware_partial_correction_selection_v1",
            "status": "ok",
            "baseline": {
                "mse_off": off_mse,
                "mse_current_q": next(item["mse"] for item in method_summary if item["method"] == "current_q"),
                "mse_additive_full_gt_oracle": oracle_mse,
                "oracle_gain": off_mse - oracle_mse,
                "n_samples_after_bank_full": n_samples,
                "n_construction": split,
                "n_future": n_samples - split,
                "n_future_selection_samples": len(rows),
                "prototype_count": n_prototypes,
                "gate_enabled": bool(self.cali.out_cali.online_gate_enabled),
            },
            "batch_semantics": {
                "sample_0": "first forecast origin in a B=P+1 batch",
                "sample_i": "origin sample_0 plus i raw time steps",
                "latest_sample": "sample B-1 (or last available sample in a truncated final batch)",
                "partial_feedback": "sample 0 first effective P labels are available at the current origin",
                "adjust_pred": "for sample i, post-update forecast replaces P-i:H; prefix [0:P-i) remains pre-update",
                "q_current": "query of the latest sample in the current batch, q[-1], never q[0] by assumption",
                "counterfactual_scope": "selected actions are evaluated before/after the actual formal adapter update but are not fed into the optimizer in this shadow-only diagnostic",
            },
            "selection": {
                "methods": method_summary,
                "q_topk": [4, 8, 16],
                "partial_score": "MSE(C_obs, gated candidate v[:P]) when gate is enabled; raw score also reported per batch",
                "off_candidate": "zero correction with no threshold",
            },
            "period_statistics": period_statistics,
            "batches": batch_meta,
            "sample_rows": rows,
            "by_period": by_period,
            "construction": {
                "fit": "MiniBatchKMeans on first-half post-shadow ideal additive correction",
                "key_fit": "per-slot normalized q centroid on the same construction assignments",
                "future_gt_usage": "future labels only evaluate full-horizon oracle and realized losses; partial action uses sample 0 first P only",
            },
        }

    @torch.no_grad()
    def _collect_prototype_representation_samples(
        self,
        y_base,
        source_delta,
        frequency_delta,
        ground_truth,
        query,
        first_sample_id,
        official_mse=None,
        query_pre=None,
    ):
        """Collect compact shadow samples after the online bank is full.

        The tensors are kept in float16 on CPU.  Only the ideal correction
        C=Y_gt-(Y_base+source_delta+frequency_delta), Y_base, and q are
        needed by the later representation-only fit.
        """
        if not (
            self.prototype_representation_diagnostic_enabled
            or self.observable_state_utility_diagnostic_enabled
            or self.temporal_correction_persistence_diagnostic_enabled
            or self.period_partial_correction_diagnostic_enabled
        ):
            return
        if self.cali.out_cali.online_count < self.cali.out_cali.n_online:
            return
        y_ref = y_base + source_delta + frequency_delta
        correction = ground_truth - y_ref
        for offset in range(ground_truth.shape[0]):
            record = {
                    "sample_idx": int(first_sample_id + offset),
                    "y_base": y_base[offset]
                    .detach()
                    .cpu()
                    .to(torch.float16)
                    .contiguous(),
                    "correction": correction[offset]
                    .detach()
                    .cpu()
                    .to(torch.float16)
                    .contiguous(),
                    "query": query[offset]
                    .detach()
                    .cpu()
                    .to(torch.float16)
                    .contiguous(),
                    "official_mse": (
                        float(official_mse[offset].item())
                        if official_mse is not None
                        else None
                    ),
                }
            if self.observable_state_utility_diagnostic_enabled:
                record["source_delta"] = (
                    source_delta[offset].detach().cpu().to(torch.float16)
                    .contiguous()
                )
                record["frequency_delta"] = (
                    frequency_delta[offset].detach().cpu().to(torch.float16)
                    .contiguous()
                )
                if query_pre is not None:
                    record["query_pre"] = (
                        query_pre[offset].detach().cpu().to(torch.float16)
                        .contiguous()
                    )
            self.prototype_representation_samples.append(record)

    @staticmethod
    def _representation_affine_loss_matrix(
        y_base, correction, affine_a, affine_b
    ):
        """Compute affine expert losses with BLAS-sized matrix products."""
        base = y_base.reshape(y_base.shape[0], -1).float()
        target = correction.reshape(correction.shape[0], -1).float()
        slopes = affine_a.reshape(affine_a.shape[0], -1).float()
        intercepts = affine_b.reshape(affine_b.shape[0], -1).float()
        dimension = float(target.shape[1])
        target_sq = target.square().sum(dim=1, keepdim=True)
        prediction_sq = (
            base.square() @ slopes.square().transpose(0, 1)
            + 2.0 * base @ (slopes * intercepts).transpose(0, 1)
            + intercepts.square().sum(dim=1).unsqueeze(0)
        )
        cross = (
            (target * base) @ slopes.transpose(0, 1)
            + target @ intercepts.transpose(0, 1)
        )
        return (target_sq + prediction_sq - 2.0 * cross).clamp_min(0.0) / dimension

    @staticmethod
    def _representation_evaluate(
        y_base,
        correction,
        additive_values,
        affine_a,
        affine_b,
        chunk_size=2048,
    ):
        """Evaluate offline-fitted representation candidates in chunks."""
        n_samples = int(correction.shape[0])
        n_prototypes = int(additive_values.shape[0])
        off_sum = 0.0
        additive_sum = 0.0
        affine_sum = 0.0
        additive_off = 0
        affine_off = 0
        additive_counts = torch.zeros(n_prototypes, dtype=torch.long)
        affine_counts = torch.zeros(n_prototypes, dtype=torch.long)
        flat_values = additive_values.reshape(n_prototypes, -1).float()
        value_sq = flat_values.square().sum(dim=1).unsqueeze(0)
        dimension = float(flat_values.shape[1])
        for start in range(0, n_samples, chunk_size):
            end = min(n_samples, start + chunk_size)
            base_chunk = y_base[start:end].float()
            correction_chunk = correction[start:end].float()
            flat_base = base_chunk.reshape(end - start, -1)
            flat_correction = correction_chunk.reshape(end - start, -1)
            off_loss = correction_chunk.square().mean(dim=(1, 2))
            additive_loss = (
                flat_correction.square().sum(dim=1, keepdim=True)
                + value_sq
                - 2.0 * flat_correction @ flat_values.transpose(0, 1)
            ).clamp_min(0.0) / dimension
            affine_loss = Adapter._representation_affine_loss_matrix(
                base_chunk,
                correction_chunk,
                affine_a,
                affine_b,
            )
            additive_all = torch.cat(
                [off_loss.unsqueeze(1), additive_loss], dim=1
            )
            affine_all = torch.cat([off_loss.unsqueeze(1), affine_loss], dim=1)
            additive_best, additive_index = additive_all.min(dim=1)
            affine_best, affine_index = affine_all.min(dim=1)
            off_sum += float(off_loss.sum().item())
            additive_sum += float(additive_best.sum().item())
            affine_sum += float(affine_best.sum().item())
            additive_off += int((additive_index == 0).sum().item())
            affine_off += int((affine_index == 0).sum().item())
            if (additive_index > 0).any():
                counts = torch.bincount(
                    additive_index[additive_index > 0] - 1,
                    minlength=n_prototypes,
                )
                additive_counts += counts.cpu()
            if (affine_index > 0).any():
                counts = torch.bincount(
                    affine_index[affine_index > 0] - 1,
                    minlength=n_prototypes,
                )
                affine_counts += counts.cpu()
        denom = max(1, n_samples)
        return {
            "mse_off": off_sum / denom,
            "mse_oracle": additive_sum / denom,
            "mse_affine_oracle": affine_sum / denom,
            "off_ratio_additive": additive_off / denom,
            "off_ratio_affine": affine_off / denom,
            "prototype_counts_additive": additive_counts.tolist(),
            "prototype_counts_affine": affine_counts.tolist(),
        }

    @staticmethod
    def _representation_affine_fit(y_base, correction, initial_assignment, n_prototypes):
        """Fit a small mixture of elementwise output-space affine experts."""
        assignment = initial_assignment.clone().long()
        n_samples = int(correction.shape[0])
        a = torch.zeros(
            n_prototypes, correction.shape[1], correction.shape[2], dtype=torch.float32
        )
        b = torch.zeros_like(a)
        for _ in range(10):
            old_assignment = assignment.clone()
            for prototype in range(n_prototypes):
                mask = assignment == prototype
                if not bool(mask.any()):
                    continue
                x = y_base[mask].float()
                target = correction[mask].float()
                x_mean = x.mean(dim=0)
                target_mean = target.mean(dim=0)
                centered_x = x - x_mean
                centered_target = target - target_mean
                variance = centered_x.square().mean(dim=0)
                covariance = (centered_x * centered_target).mean(dim=0)
                fitted_a = torch.where(
                    variance > 1e-12,
                    covariance / variance.clamp_min(1e-12),
                    torch.zeros_like(variance),
                )
                a[prototype] = fitted_a
                b[prototype] = target_mean - fitted_a * x_mean
            new_parts = []
            for start in range(0, n_samples, 2048):
                end = min(n_samples, start + 2048)
                losses = Adapter._representation_affine_loss_matrix(
                    y_base[start:end],
                    correction[start:end],
                    a,
                    b,
                )
                new_parts.append(losses.argmin(dim=1))
            assignment = torch.cat(new_parts, dim=0)
            if torch.equal(assignment, old_assignment):
                break
        # Ensure parameters correspond to the final assignment.
        for prototype in range(n_prototypes):
            mask = assignment == prototype
            if not bool(mask.any()):
                continue
            x = y_base[mask].float()
            target = correction[mask].float()
            x_mean = x.mean(dim=0)
            target_mean = target.mean(dim=0)
            centered_x = x - x_mean
            centered_target = target - target_mean
            variance = centered_x.square().mean(dim=0)
            covariance = (centered_x * centered_target).mean(dim=0)
            fitted_a = torch.where(
                variance > 1e-12,
                covariance / variance.clamp_min(1e-12),
                torch.zeros_like(variance),
            )
            a[prototype] = fitted_a
            b[prototype] = target_mean - fitted_a * x_mean
        return a, b, assignment

    @staticmethod
    def _representation_route_labels(
        y_base,
        correction,
        additive_values,
        chunk_size=2048,
    ):
        """Return null/additive oracle labels and per-sample losses."""
        n_samples = int(correction.shape[0])
        n_prototypes = int(additive_values.shape[0])
        values = additive_values.reshape(n_prototypes, -1).float()
        value_sq = values.square().sum(dim=1).unsqueeze(0)
        dimension = float(values.shape[1])
        labels = []
        losses = []
        for start in range(0, n_samples, chunk_size):
            end = min(n_samples, start + chunk_size)
            flat_correction = correction[start:end].float().reshape(
                end - start, -1
            )
            off_loss = flat_correction.square().mean(dim=1)
            additive_loss = (
                flat_correction.square().sum(dim=1, keepdim=True)
                + value_sq
                - 2.0 * flat_correction @ values.transpose(0, 1)
            ).clamp_min(0.0) / dimension
            all_loss = torch.cat([off_loss.unsqueeze(1), additive_loss], dim=1)
            best_loss, best_label = all_loss.min(dim=1)
            labels.append(best_label.cpu())
            losses.append(best_loss.cpu())
        return torch.cat(labels), torch.cat(losses)

    @staticmethod
    def _representation_q_centroid_stats(q_features, labels, n_clusters):
        """Compute per-cluster q centroid and intra-cluster cosine stats."""
        centroids = torch.zeros(
            n_clusters, q_features.shape[1], dtype=torch.float32
        )
        stats = []
        for cluster in range(n_clusters):
            mask = labels == cluster
            count = int(mask.sum().item())
            if count:
                points = q_features[mask]
                centroid = F.normalize(points.mean(dim=0, keepdim=True), dim=1)
                centroids[cluster] = centroid.squeeze(0)
                cosine = points @ centroids[cluster]
                stats.append(
                    {
                        "cluster_id": cluster,
                        "count": count,
                        "intra_cos_mean": float(cosine.mean().item()),
                        "intra_cos_std": float(cosine.std().item())
                        if count > 1
                        else 0.0,
                    }
                )
            else:
                stats.append(
                    {
                        "cluster_id": cluster,
                        "count": 0,
                        "intra_cos_mean": None,
                        "intra_cos_std": None,
                    }
                )
        return centroids, stats

    @staticmethod
    def _representation_classification_metrics(prediction, truth):
        """Return accuracy, balanced accuracy and a 17-way confusion matrix."""
        prediction = prediction.long().cpu()
        truth = truth.long().cpu()
        n_classes = 17
        confusion = torch.zeros(n_classes, n_classes, dtype=torch.long)
        for true_label, predicted_label in zip(truth.tolist(), prediction.tolist()):
            if 0 <= true_label < n_classes and 0 <= predicted_label < n_classes:
                confusion[true_label, predicted_label] += 1
        recalls = []
        for class_id in range(n_classes):
            count = int(confusion[class_id].sum().item())
            if count:
                recalls.append(
                    float(confusion[class_id, class_id].item()) / count
                )
        return {
            "accuracy": float((prediction == truth).float().mean().item()),
            "balanced_accuracy": float(sum(recalls) / max(1, len(recalls))),
            "off_precision": (
                float(confusion[0, 0].item())
                / max(1, int(confusion[:, 0].sum().item()))
            ),
            "off_recall": (
                float(confusion[0, 0].item())
                / max(1, int(confusion[0, :].sum().item()))
                if int(confusion[0, :].sum().item())
                else None
            ),
            "prototype_class_accuracy": [
                (
                    float(confusion[class_id, class_id].item())
                    / max(1, int(confusion[class_id, :].sum().item()))
                )
                if int(confusion[class_id, :].sum().item())
                else None
                for class_id in range(1, n_classes)
            ],
            "confusion_matrix": confusion.tolist(),
        }

    @staticmethod
    def _representation_route_mse(correction, additive_values, labels):
        """Evaluate a predicted null/additive route against ideal correction."""
        selected = torch.zeros_like(correction)
        valid = labels.gt(0)
        if bool(valid.any()):
            selected[valid] = additive_values[labels[valid] - 1]
        return (correction - selected).square().mean(dim=(1, 2))

    @staticmethod
    def _representation_rank_correlation(x, y):
        """Compute a diagnostic Spearman estimate for pair distances."""
        import numpy as np

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.size < 2 or y.size < 2:
            return None

        def ranks(values):
            order = np.argsort(values, kind="mergesort")
            ranked = np.empty(values.size, dtype=np.float64)
            ranked[order] = np.arange(values.size, dtype=np.float64)
            return ranked

        rx = ranks(x)
        ry = ranks(y)
        sx = float(rx.std())
        sy = float(ry.std())
        if sx == 0.0 or sy == 0.0:
            return None
        return float(np.corrcoef(rx, ry)[0, 1])

    @staticmethod
    def _representation_fit_probe(
        q_features,
        labels,
        kind,
        device,
        fit_count=None,
        max_epochs=40,
    ):
        """Fit on construction only, with a temporal validation tail, and predict all samples."""
        torch.manual_seed(0)
        n_samples, feature_dim = q_features.shape
        fit_count = n_samples if fit_count is None else int(fit_count)
        fit_count = max(1, min(fit_count, n_samples))
        train_end = max(1, int(0.8 * fit_count))
        if train_end >= fit_count:
            train_end = fit_count - 1
        if train_end <= 0:
            train_end = fit_count
        if kind == "linear":
            make_model = lambda: torch.nn.Linear(feature_dim, 17)
        elif kind == "mlp":
            hidden = min(128, feature_dim)
            make_model = lambda: torch.nn.Sequential(
                torch.nn.Linear(feature_dim, hidden),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden, 17),
            )
        else:
            raise ValueError(f"Unknown probe kind: {kind}")
        features = q_features.to(device=device, dtype=torch.float32)
        target = labels.to(device=device, dtype=torch.long)
        optimizer_kwargs = {"lr": 1e-2, "weight_decay": 1e-4}
        model = make_model().to(device)
        optimizer = torch.optim.Adam(model.parameters(), **optimizer_kwargs)
        best_val = float("inf")
        best_epoch = 1
        stale = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss = F.cross_entropy(
                model(features[:train_end]), target[:train_end]
            )
            train_loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                if train_end < fit_count:
                    val_loss = float(
                        F.cross_entropy(
                            model(features[train_end:fit_count]),
                            target[train_end:fit_count],
                        ).item()
                    )
                else:
                    val_loss = float(train_loss.item())
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
                if stale >= 6:
                    break
        final_model = make_model().to(device)
        final_optimizer = torch.optim.Adam(
            final_model.parameters(), **optimizer_kwargs
        )
        for _ in range(max(1, best_epoch)):
            final_model.train()
            final_optimizer.zero_grad(set_to_none=True)
            final_loss = F.cross_entropy(
                final_model(features[:fit_count]), target[:fit_count]
            )
            final_loss.backward()
            final_optimizer.step()
        final_model.eval()
        with torch.no_grad():
            prediction = final_model(features).argmax(dim=1).cpu()
        del model, final_model, optimizer, final_optimizer, features, target
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return prediction, {
            "best_epoch": int(best_epoch),
            "validation_loss": float(best_val),
            "train_samples": int(train_end),
            "validation_samples": int(fit_count - train_end),
        }

    def _prototype_correction_query_alignment_report(
        self,
        y_base,
        correction,
        queries,
        additive_values,
        official_mse,
    ):
        """Diagnose whether frozen q can route ideal additive correction modes."""
        n_samples = int(correction.shape[0])
        split = n_samples // 2
        sample_records = sorted(
            self.prototype_representation_samples,
            key=lambda item: int(item["sample_idx"]),
        )
        if split <= 0 or n_samples - split <= 0:
            return {
                "semantics": "correction_query_alignment_v1",
                "status": "insufficient_samples_for_temporal_split",
            }
        oracle_labels, oracle_losses = self._representation_route_labels(
            y_base, correction, additive_values
        )
        q_features = F.normalize(
            queries.reshape(n_samples, -1).float(), dim=1
        ).cpu()
        construction_labels = oracle_labels[:split]
        future_labels = oracle_labels[split:]
        construction_q = q_features[:split]
        future_q = q_features[split:]
        n_clusters = int(additive_values.shape[0] + 1)
        construction_centroids, construction_stats = (
            self._representation_q_centroid_stats(
                construction_q, construction_labels, n_clusters
            )
        )
        future_centroids, future_stats = self._representation_q_centroid_stats(
            future_q, future_labels, n_clusters
        )
        positive_ids = [
            cluster
            for cluster in range(1, n_clusters)
            if int((construction_labels == cluster).sum().item()) > 0
        ]
        if not positive_ids:
            return {
                "semantics": "correction_query_alignment_v1",
                "status": "no_positive_correction_clusters",
            }
        positive_centroids = construction_centroids[positive_ids]
        sim16_construction = construction_q @ positive_centroids.transpose(0, 1)
        sim16_future = future_q @ positive_centroids.transpose(0, 1)
        centroid16_labels_construction = torch.tensor(
            [
                positive_ids[int(index)]
                for index in sim16_construction.argmax(dim=1).tolist()
            ],
            dtype=torch.long,
        )
        centroid16_labels_future = torch.tensor(
            [
                positive_ids[int(index)]
                for index in sim16_future.argmax(dim=1).tolist()
            ],
            dtype=torch.long,
        )
        null_available = int((construction_labels == 0).sum().item()) > 0
        route17_ids = ([0] if null_available else []) + positive_ids
        route17_centroids = construction_centroids[route17_ids]
        sim17_construction = construction_q @ route17_centroids.transpose(0, 1)
        sim17_future = future_q @ route17_centroids.transpose(0, 1)
        centroid17_labels_construction = torch.tensor(
            [
                route17_ids[int(index)]
                for index in sim17_construction.argmax(dim=1).tolist()
            ],
            dtype=torch.long,
        )
        centroid17_labels_future = torch.tensor(
            [
                route17_ids[int(index)]
                for index in sim17_future.argmax(dim=1).tolist()
            ],
            dtype=torch.long,
        )
        centroid16_labels = torch.cat(
            [centroid16_labels_construction, centroid16_labels_future]
        )
        centroid17_labels = torch.cat(
            [centroid17_labels_construction, centroid17_labels_future]
        )
        probe_device = (
            self.cali.out_cali.static_keys.device
            if hasattr(self.cali.out_cali, "static_keys")
            else torch.device("cpu")
        )
        linear_labels, linear_meta = self._representation_fit_probe(
            q_features,
            oracle_labels,
            "linear",
            probe_device,
            fit_count=split,
        )
        mlp_labels, mlp_meta = self._representation_fit_probe(
            q_features,
            oracle_labels,
            "mlp",
            probe_device,
            fit_count=split,
        )
        future_correction = correction[split:]
        future_oracle_mse = oracle_losses[split:]
        future_off_mse = future_correction.square().mean(dim=(1, 2))
        centroid16_mse = self._representation_route_mse(
            future_correction, additive_values, centroid16_labels_future
        )
        centroid17_mse = self._representation_route_mse(
            future_correction, additive_values, centroid17_labels_future
        )
        linear_mse = self._representation_route_mse(
            future_correction, additive_values, linear_labels[split:]
        )
        mlp_mse = self._representation_route_mse(
            future_correction, additive_values, mlp_labels[split:]
        )
        primary_centroid_mse = (
            centroid17_mse if null_available else centroid16_mse
        )
        primary_centroid_labels = (
            centroid17_labels if null_available else centroid16_labels
        )
        future_labels_only = future_labels

        def metrics_for(prediction):
            return self._representation_classification_metrics(
                prediction[split:], future_labels_only
            )

        centroid16_metrics = metrics_for(centroid16_labels)
        centroid17_metrics = metrics_for(centroid17_labels)
        linear_metrics = metrics_for(linear_labels)
        mlp_metrics = metrics_for(mlp_labels)

        def safe_mean(values):
            return float(values.mean().item()) if values.numel() else None

        off_future = safe_mean(future_off_mse)
        oracle_future = safe_mean(future_oracle_mse)
        official_value = (
            float(official_mse[split:].nanmean().item())
            if official_mse is not None
            and bool(torch.isfinite(official_mse[split:]).any())
            else None
        )
        oracle_gain = off_future - oracle_future

        def recovery(route_mse):
            route_value = safe_mean(route_mse)
            if route_value is None or abs(oracle_gain) < 1e-12:
                return None
            return (off_future - route_value) / oracle_gain

        temporal_values = []
        cluster_stats = []
        for cluster in range(n_clusters):
            c_count = int((construction_labels == cluster).sum().item())
            f_count = int((future_labels == cluster).sum().item())
            temporal = None
            if c_count and f_count:
                temporal = float(
                    (
                        construction_centroids[cluster]
                        * future_centroids[cluster]
                    ).sum().item()
                )
                temporal_values.append(temporal)
            cstat = construction_stats[cluster]
            fstat = future_stats[cluster]
            cluster_stats.append(
                {
                    "cluster_id": cluster,
                    "construction_count": c_count,
                    "future_count": f_count,
                    "construction_intra_cos": cstat["intra_cos_mean"],
                    "construction_intra_cos_std": cstat["intra_cos_std"],
                    "future_intra_cos": fstat["intra_cos_mean"],
                    "future_intra_cos_std": fstat["intra_cos_std"],
                    "temporal_centroid_cos": temporal,
                }
            )

        def pairwise_centroid_cos(centroids, ids):
            values = []
            for left in range(len(ids)):
                for right in range(left + 1, len(ids)):
                    values.append(
                        float(
                            (
                                centroids[ids[left]]
                                * centroids[ids[right]]
                            ).sum().item()
                        )
                    )
            return values

        positive_inter = pairwise_centroid_cos(
            construction_centroids, positive_ids
        )
        all_ids = ([0] if null_available else []) + positive_ids
        all_inter = pairwise_centroid_cos(construction_centroids, all_ids)
        import numpy as np

        v_flat = additive_values.reshape(additive_values.shape[0], -1).float()
        v_distances = []
        q_distances = []
        for left in range(len(positive_ids)):
            for right in range(left + 1, len(positive_ids)):
                first = positive_ids[left] - 1
                second = positive_ids[right] - 1
                v_distances.append(
                    float((v_flat[first] - v_flat[second]).norm().item())
                )
                q_distances.append(
                    float(
                        1.0
                        - (
                            positive_centroids[left]
                            * positive_centroids[right]
                        ).sum().item()
                    )
                )
        temporal_summary = {
            "mean": float(np.mean(temporal_values))
            if temporal_values
            else None,
            "median": float(np.median(temporal_values))
            if temporal_values
            else None,
            "min": float(np.min(temporal_values))
            if temporal_values
            else None,
            "max": float(np.max(temporal_values))
            if temporal_values
            else None,
        }

        def mean_or_none(values):
            return float(np.mean(values)) if values else None

        q_intra_values = [
            row["construction_intra_cos"]
            for row in cluster_stats
            if row["construction_intra_cos"] is not None
        ]
        q_future_intra_values = [
            row["future_intra_cos"]
            for row in cluster_stats
            if row["future_intra_cos"] is not None
        ]
        q_geometry_corr = self._representation_rank_correlation(
            q_distances, v_distances
        )
        official_sample_values = (
            [
                item.get("official_mse")
                for item in sample_records
            ]
            if official_mse is not None
            else [None] * n_samples
        )
        sample_rows = []
        for index in range(n_samples):
            sample_rows.append(
                {
                    "sample_idx": int(
                        sample_records[index]["sample_idx"]
                    ),
                    "split": "construction" if index < split else "future",
                    "oracle_cluster": int(oracle_labels[index].item()),
                    "centroid_prediction": int(
                        primary_centroid_labels[index].item()
                    ),
                    "centroid16_prediction": int(
                        centroid16_labels[index].item()
                    ),
                    "centroid17_prediction": int(
                        centroid17_labels[index].item()
                    ),
                    "linear_prediction": int(linear_labels[index].item()),
                    "mlp_prediction": int(mlp_labels[index].item()),
                    "l_off": float(
                        correction[index].square().mean().item()
                    ),
                    "l_oracle": float(oracle_losses[index].item()),
                    "l_current": (
                        float(official_sample_values[index])
                        if official_sample_values[index] is not None
                        else None
                    ),
                }
            )
        future_primary_mse = safe_mean(primary_centroid_mse)
        summary = {
            "mse_off": off_future,
            "mse_current": official_value,
            "mse_oracle": oracle_future,
            "mse_corr_centroid": future_primary_mse,
            "mse_corr_centroid_16": safe_mean(centroid16_mse),
            "mse_corr_centroid_17": safe_mean(centroid17_mse),
            "mse_linear_probe": safe_mean(linear_mse),
            "mse_mlp_probe": safe_mean(mlp_mse),
            "oracle_gain": oracle_gain,
            "gain_recovery_centroid": recovery(primary_centroid_mse),
            "gain_recovery_centroid_16": recovery(centroid16_mse),
            "gain_recovery_centroid_17": recovery(centroid17_mse),
            "gain_recovery_linear": recovery(linear_mse),
            "gain_recovery_mlp": recovery(mlp_mse),
            "regret_centroid": (
                future_primary_mse - oracle_future
                if future_primary_mse is not None
                else None
            ),
            "regret_linear": safe_mean(linear_mse) - oracle_future,
            "regret_mlp": safe_mean(mlp_mse) - oracle_future,
            "centroid_accuracy": (
                centroid17_metrics["accuracy"]
                if null_available
                else centroid16_metrics["accuracy"]
            ),
            "centroid_balanced_accuracy": (
                centroid17_metrics["balanced_accuracy"]
                if null_available
                else centroid16_metrics["balanced_accuracy"]
            ),
            "centroid16_accuracy": centroid16_metrics["accuracy"],
            "centroid17_accuracy": centroid17_metrics["accuracy"],
            "centroid16_accuracy_nonnull": (
                float(
                    (
                        centroid16_labels_future[future_labels.gt(0)]
                        == future_labels[future_labels.gt(0)]
                    ).float().mean().item()
                )
                if bool(future_labels.gt(0).any())
                else None
            ),
            "linear_accuracy": linear_metrics["accuracy"],
            "linear_balanced_accuracy": linear_metrics["balanced_accuracy"],
            "mlp_accuracy": mlp_metrics["accuracy"],
            "mlp_balanced_accuracy": mlp_metrics["balanced_accuracy"],
            "centroid_off_precision": (
                centroid17_metrics["off_precision"]
                if null_available
                else centroid16_metrics["off_precision"]
            ),
            "centroid_off_recall": (
                centroid17_metrics["off_recall"]
                if null_available
                else centroid16_metrics["off_recall"]
            ),
            "linear_off_precision": linear_metrics["off_precision"],
            "linear_off_recall": linear_metrics["off_recall"],
            "mlp_off_precision": mlp_metrics["off_precision"],
            "mlp_off_recall": mlp_metrics["off_recall"],
            "temporal_q_similarity_mean": temporal_summary["mean"],
            "temporal_q_similarity_median": temporal_summary["median"],
            "temporal_q_similarity_min": temporal_summary["min"],
            "temporal_q_similarity_max": temporal_summary["max"],
            "q_intra_construction_mean": mean_or_none(q_intra_values),
            "q_intra_future_mean": mean_or_none(q_future_intra_values),
            "q_inter_centroid_cos_positive_mean": mean_or_none(positive_inter),
            "q_inter_centroid_cos_all_mean": mean_or_none(all_inter),
            "q_intra_inter_margin_positive": (
                mean_or_none(q_intra_values) - mean_or_none(positive_inter)
                if q_intra_values and positive_inter
                else None
            ),
            "q_correction_geometry_corr": q_geometry_corr,
            "null_construction_count": int(
                (construction_labels == 0).sum().item()
            ),
            "null_future_count": int((future_labels == 0).sum().item()),
            "probe_linear_best_epoch": linear_meta["best_epoch"],
            "probe_mlp_best_epoch": mlp_meta["best_epoch"],
            "probe_linear_validation_loss": linear_meta["validation_loss"],
            "probe_mlp_validation_loss": mlp_meta["validation_loss"],
        }
        return {
            "semantics": "correction_query_alignment_v1",
            "status": "ok",
            "summary": summary,
            "cluster_stats": cluster_stats,
            "sample_rows": sample_rows,
            "confusion_matrices": {
                "centroid16": centroid16_metrics["confusion_matrix"],
                "centroid17": centroid17_metrics["confusion_matrix"],
                "linear": linear_metrics["confusion_matrix"],
                "mlp": mlp_metrics["confusion_matrix"],
            },
            "classification": {
                "centroid16": centroid16_metrics,
                "centroid17": centroid17_metrics,
                "linear": linear_metrics,
                "mlp": mlp_metrics,
            },
            "temporal_similarity_by_cluster": [
                {
                    "cluster_id": cluster,
                    "temporal_centroid_cos": row["temporal_centroid_cos"],
                }
                for cluster, row in enumerate(cluster_stats)
                if row["temporal_centroid_cos"] is not None
            ],
            "geometry": {
                "q_centroid_distance": q_distances,
                "correction_value_distance": v_distances,
                "pair_count": len(q_distances),
                "spearman_q_vs_correction_distance": q_geometry_corr,
            },
        }

    @staticmethod
    def _observable_utility_matrix(correction, additive_values, chunk_size=2048):
        """Compute U_ij = L_off_i - L(Y_ref_i + v_j, Y_gt_i)."""
        n_samples = int(correction.shape[0])
        values = additive_values.reshape(additive_values.shape[0], -1).float()
        value_sq = values.square().sum(dim=1).unsqueeze(0)
        dimension = float(values.shape[1])
        rows = []
        for start in range(0, n_samples, chunk_size):
            end = min(n_samples, start + chunk_size)
            target = correction[start:end].float().reshape(end - start, -1)
            off_loss = target.square().mean(dim=1, keepdim=True)
            loss = (
                target.square().sum(dim=1, keepdim=True)
                + value_sq
                - 2.0 * target @ values.transpose(0, 1)
            ).clamp_min(0.0) / dimension
            rows.append((off_loss - loss).cpu())
        return torch.cat(rows, dim=0)

    @staticmethod
    def _observable_state_features(samples, state):
        """Build only inference-time observable state vectors."""
        def stack(name, fallback=None):
            values = [item.get(name, fallback(item) if fallback else None) for item in samples]
            if any(value is None for value in values):
                raise ValueError(f"Missing observable state component: {name}")
            return torch.stack(values).float().reshape(len(samples), -1)

        q = stack("query")
        if state == "q":
            return q, {"description": "current normalized query q"}
        q_pre = stack("query_pre", fallback=lambda item: item["query"])
        if state == "q_pre":
            return q_pre, {
                "description": "query network output before final L2 normalization",
            }
        y_base = stack("y_base")
        components = [q_pre, y_base]
        if state == "qpre_ybase":
            return torch.cat(components, dim=1), {
                "description": "q_pre concatenated with Y_base",
            }
        source = stack("source_delta")
        components.append(source)
        if state == "qpre_ybase_source":
            return torch.cat(components, dim=1), {
                "description": "q_pre, Y_base, and Delta_source",
            }
        frequency = stack("frequency_delta")
        components.append(frequency)
        if state == "full_response_state":
            return torch.cat(components, dim=1), {
                "description": "q_pre, Y_base, Delta_source, and Delta_frequency",
            }
        raise ValueError(f"Unknown observable state: {state}")

    @staticmethod
    def _observable_prepare_features(
        features, fit_count, max_pca_dim=128, allow_pca=True
    ):
        """Standardize and optionally fit construction-only PCA."""
        import numpy as np

        features = features.float().cpu()
        n_samples, input_dim = features.shape
        fit_count = max(1, min(int(fit_count), n_samples))
        train_end = max(1, int(0.8 * fit_count))
        if train_end >= fit_count:
            train_end = fit_count - 1 if fit_count > 1 else fit_count
        train = features[:train_end]
        mean = train.mean(dim=0)
        std = train.std(dim=0, unbiased=False).clamp_min(1e-6)
        standardized = (features - mean) / std
        components = None
        if allow_pca and input_dim > max_pca_dim and train_end > 1:
            pca_rows = min(train_end, 4096)
            sample = standardized[:pca_rows]
            n_components = min(max_pca_dim, sample.shape[0] - 1, input_dim)
            if n_components > 0:
                _, _, components = torch.pca_lowrank(
                    sample, q=n_components, center=False, niter=2
                )
                standardized = standardized @ components
        meta = {
            "input_dim": int(input_dim),
            "output_dim": int(standardized.shape[1]),
            "standardization_fit_samples": int(train_end),
            "pca_used": components is not None,
            "pca_components": (
                int(components.shape[1]) if components is not None else None
            ),
            "pca_fit_samples": (
                int(min(train_end, 4096)) if components is not None else None
            ),
            "normalization": "construction train prefix only",
        }
        return standardized.contiguous(), meta

    @staticmethod
    def _observable_fit_linear(features, utility, fit_count, device):
        """Fit a multi-output linear utility probe twice: train-only and all construction."""
        n_samples = int(features.shape[0])
        fit_count = min(int(fit_count), n_samples)
        train_end = max(1, int(0.8 * fit_count))
        if train_end >= fit_count:
            train_end = fit_count - 1 if fit_count > 1 else fit_count
        target_mean = utility[:train_end].mean(dim=0)
        target_std = utility[:train_end].std(dim=0, unbiased=False).clamp_min(1e-6)

        def fit_coef(end):
            x = features[:end].to(device=device, dtype=torch.float32)
            y = ((utility[:end] - target_mean) / target_std).to(
                device=device, dtype=torch.float32
            )
            design = torch.cat([x, torch.ones(end, 1, device=device)], dim=1)
            try:
                coef = torch.linalg.lstsq(design, y).solution
            except RuntimeError:
                coef = torch.linalg.pinv(design) @ y
            return coef

        with torch.no_grad():
            train_coef = fit_coef(train_end)
            val_x = features[train_end:fit_count].to(device=device)
            val_design = torch.cat(
                [val_x, torch.ones(val_x.shape[0], 1, device=device)], dim=1
            )
            val_pred = (
                val_design @ train_coef * target_std.to(device)
                + target_mean.to(device)
            ).cpu()
            full_coef = fit_coef(fit_count)
            future_x = features[fit_count:].to(device=device)
            future_design = torch.cat(
                [future_x, torch.ones(future_x.shape[0], 1, device=device)], dim=1
            )
            future_pred = (
                future_design @ full_coef * target_std.to(device)
                + target_mean.to(device)
            ).cpu()
        del train_coef, full_coef
        return val_pred, future_pred, {
            "probe": "linear",
            "fit": "closed_form_lstsq",
            "target_standardization": "construction_train_only",
            "train_samples": int(train_end),
            "validation_samples": int(fit_count - train_end),
        }

    @staticmethod
    def _observable_fit_mlp(features, utility, fit_count, device, max_epochs=40):
        """Fit a fixed Tiny MLP with temporal validation and no future access."""
        import copy

        torch.manual_seed(0)
        n_samples, feature_dim = features.shape
        fit_count = min(int(fit_count), n_samples)
        train_end = max(1, int(0.8 * fit_count))
        if train_end >= fit_count:
            train_end = fit_count - 1 if fit_count > 1 else fit_count
        target_mean = utility[:train_end].mean(dim=0)
        target_std = utility[:train_end].std(dim=0, unbiased=False).clamp_min(1e-6)
        hidden = min(128, int(feature_dim))
        model = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, utility.shape[1]),
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        x = features.to(device=device, dtype=torch.float32)
        y = ((utility - target_mean) / target_std).to(
            device=device, dtype=torch.float32
        )
        batch_size = 1024
        best_val = float("inf")
        best_epoch = 1
        best_state = copy.deepcopy(model.state_dict())
        stale = 0
        for epoch in range(1, max_epochs + 1):
            model.train()
            for start in range(0, train_end, batch_size):
                end = min(train_end, start + batch_size)
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x[start:end]), y[start:end])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                if train_end < fit_count:
                    val_loss = float(
                        F.mse_loss(
                            model(x[train_end:fit_count]), y[train_end:fit_count]
                        ).item()
                    )
                else:
                    val_loss = float(F.mse_loss(model(x[:train_end]), y[:train_end]).item())
            if val_loss < best_val:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= 6:
                    break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            val_pred = (
                model(x[train_end:fit_count]) * target_std.to(device)
                + target_mean.to(device)
            ).cpu()
        final_model = torch.nn.Sequential(
            torch.nn.Linear(feature_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, utility.shape[1]),
        ).to(device)
        final_optimizer = torch.optim.Adam(
            final_model.parameters(), lr=1e-3, weight_decay=1e-4
        )
        final_model.train()
        for _ in range(max(1, best_epoch)):
            for start in range(0, fit_count, batch_size):
                end = min(fit_count, start + batch_size)
                final_optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(final_model(x[start:end]), y[start:end])
                loss.backward()
                final_optimizer.step()
        final_model.eval()
        with torch.no_grad():
            future_pred = (
                final_model(x[fit_count:]) * target_std.to(device)
                + target_mean.to(device)
            ).cpu()
        del model, final_model, optimizer, final_optimizer, x, y
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return val_pred, future_pred, {
            "probe": "mlp",
            "fit": "Adam_fixed_tiny_mlp",
            "hidden_dim": int(hidden),
            "max_epochs": int(max_epochs),
            "best_epoch": int(best_epoch),
            "validation_loss_standardized": float(best_val),
            "train_samples": int(train_end),
            "validation_samples": int(fit_count - train_end),
            "target_standardization": "construction_train_only",
        }

    @staticmethod
    def _observable_route_mse(correction, additive_values, actions):
        selected = torch.zeros_like(correction)
        valid = actions.gt(0)
        if bool(valid.any()):
            selected[valid] = additive_values[actions[valid] - 1]
        return (correction - selected).square().mean(dim=(1, 2))

    @staticmethod
    def _observable_action_metrics(correction, additive_values, utility, predicted):
        """Evaluate natural max(U, 0) abstention and safety statistics."""
        best_utility, best_index = utility.max(dim=1)
        oracle_action = torch.where(
            best_utility > 0,
            best_index + 1,
            torch.zeros_like(best_index),
        )
        predicted_best, predicted_index = predicted.max(dim=1)
        action = torch.where(
            predicted_best > 0,
            predicted_index + 1,
            torch.zeros_like(predicted_index),
        )
        mse = Adapter._observable_route_mse(correction, additive_values, action)
        off = correction.square().mean(dim=(1, 2))
        oracle_mse = Adapter._observable_route_mse(
            correction, additive_values, oracle_action
        )
        selected_utility = torch.zeros_like(predicted_best)
        used = action.gt(0)
        if bool(used.any()):
            selected_utility[used] = utility[used, action[used] - 1]
        return {
            "mse_router": float(mse.mean().item()),
            "mse_off": float(off.mean().item()),
            "mse_oracle": float(oracle_mse.mean().item()),
            "oracle_gain": float((off.mean() - oracle_mse.mean()).item()),
            "memory_on_ratio": float(used.float().mean().item()),
            "positive_use_precision": (
                float((selected_utility[used] > 0).float().mean().item())
                if bool(used.any())
                else None
            ),
            "harmful_use_rate": (
                float((selected_utility[used] < 0).float().mean().item())
                if bool(used.any())
                else None
            ),
            "mean_realized_utility": float(selected_utility.mean().item()),
            "oracle_memory_on_ratio": float(oracle_action.gt(0).float().mean().item()),
            "actions": action,
            "oracle_actions": oracle_action,
            "selected_utility": selected_utility,
        }

    @staticmethod
    def _observable_prediction_correlations(predicted, utility):
        import numpy as np

        p = predicted.float().numpy()
        u = utility.float().numpy()
        flat_p, flat_u = p.reshape(-1), u.reshape(-1)
        pearson = None
        if flat_p.std() > 0 and flat_u.std() > 0:
            pearson = float(np.corrcoef(flat_p, flat_u)[0, 1])
        spearman = Adapter._representation_rank_correlation(flat_p, flat_u)
        centered_p = p - p.mean(axis=1, keepdims=True)
        centered_u = u - u.mean(axis=1, keepdims=True)
        numerator = (centered_p * centered_u).sum(axis=1)
        denominator = np.sqrt(
            (((centered_p ** 2).sum(axis=1)) * ((centered_u ** 2).sum(axis=1)))
        )
        valid = denominator > 1e-12
        per_sample = float((numerator[valid] / denominator[valid]).mean()) if valid.any() else None
        return {
            "utility_pearson": pearson,
            "utility_spearman": spearman,
            "utility_per_sample_pearson": per_sample,
        }

    def _prototype_observable_state_utility_report(self):
        """Shadow-only utility routing diagnostic over observable response states."""
        if not self.prototype_representation_samples:
            return {
                "semantics": "observable_state_utility_predictability_v1",
                "status": "no_samples_after_bank_full",
            }
        samples = sorted(
            self.prototype_representation_samples,
            key=lambda item: int(item["sample_idx"]),
        )
        required = {"source_delta", "frequency_delta", "query_pre"}
        if not required.issubset(samples[0]):
            return {
                "semantics": "observable_state_utility_predictability_v1",
                "status": "missing_observable_components",
                "missing": sorted(required.difference(samples[0])),
            }
        y_base = torch.stack([item["y_base"] for item in samples]).float()
        correction = torch.stack([item["correction"] for item in samples]).float()
        n_samples = int(correction.shape[0])
        split = n_samples // 2
        if split <= 1 or n_samples - split <= 0:
            return {
                "semantics": "observable_state_utility_predictability_v1",
                "status": "insufficient_samples_for_temporal_split",
                "n_samples": n_samples,
            }
        from sklearn.cluster import MiniBatchKMeans
        import numpy as np

        construction_array = correction[:split].reshape(split, -1).numpy().astype(np.float32)
        n_prototypes = min(16, split)
        kmeans = MiniBatchKMeans(
            n_clusters=n_prototypes,
            random_state=0,
            batch_size=min(512, split),
            n_init=1,
            max_iter=20,
        )
        kmeans.fit(construction_array)
        additive_values = torch.from_numpy(
            kmeans.cluster_centers_.astype(np.float32)
        ).reshape(n_prototypes, correction.shape[1], correction.shape[2])
        utility = self._observable_utility_matrix(correction, additive_values)
        states = [
            "q",
            "q_pre",
            "qpre_ybase",
            "qpre_ybase_source",
            "full_response_state",
        ]
        probe_device = (
            self.cali.out_cali.static_keys.device
            if hasattr(self.cali.out_cali, "static_keys")
            else torch.device("cpu")
        )
        train_end = max(1, int(0.8 * split))
        baseline_off = correction[split:].square().mean(dim=(1, 2))
        utility_future = utility[split:]
        oracle_future = self._observable_action_metrics(
            correction[split:], additive_values, utility_future, utility_future
        )
        official = torch.stack(
            [
                torch.tensor(item.get("official_mse"), dtype=torch.float32)
                if item.get("official_mse") is not None
                else torch.tensor(float("nan"))
                for item in samples
            ]
        )
        finite_official = official[split:][torch.isfinite(official[split:])]
        summary_rows = []
        feature_info = []
        sample_rows = []
        for state in states:
            raw_features, state_meta = self._observable_state_features(samples, state)
            features, feature_meta = self._observable_prepare_features(
                raw_features,
                split,
                allow_pca=state not in {"q", "q_pre"},
            )
            feature_info.append(
                {
                    "state": state,
                    **state_meta,
                    **feature_meta,
                    "q_pre_source": (
                        "TPAPrototypeAdapter._get_query_with_pre -> query_net(combined)"
                        if state in {"q_pre", "qpre_ybase", "qpre_ybase_source", "full_response_state"}
                        else None
                    ),
                    "q_pre_shape_per_sample": (
                        list(samples[0]["query_pre"].shape)
                        if state in {"q_pre", "qpre_ybase", "qpre_ybase_source", "full_response_state"}
                        else None
                    ),
                    "frequency_aware_state": "skipped: no stable pre-modulation frequency feature is exposed without changing inference",
                }
            )
            for probe in ("linear", "mlp"):
                if probe == "linear":
                    val_pred, future_pred, probe_meta = self._observable_fit_linear(
                        features, utility, split, probe_device
                    )
                else:
                    val_pred, future_pred, probe_meta = self._observable_fit_mlp(
                        features, utility, split, probe_device
                    )
                validation_correction = correction[train_end:split]
                validation_utility = utility[train_end:split]
                val_metrics = self._observable_action_metrics(
                    validation_correction,
                    additive_values,
                    validation_utility,
                    val_pred,
                )
                future_metrics = self._observable_action_metrics(
                    correction[split:],
                    additive_values,
                    utility[split:],
                    future_pred,
                )
                oracle_gain = future_metrics["oracle_gain"]
                val_gain = val_metrics["oracle_gain"]
                route_gain = future_metrics["mse_off"] - future_metrics["mse_router"]
                val_route_gain = val_metrics["mse_off"] - val_metrics["mse_router"]
                future_corr = self._observable_prediction_correlations(
                    future_pred, utility[split:]
                )
                top1 = float(
                    (
                        future_metrics["actions"]
                        == future_metrics["oracle_actions"]
                    ).float().mean().item()
                )
                row = {
                    "state": state,
                    "probe": probe,
                    "mse_off": future_metrics["mse_off"],
                    "mse_oracle": future_metrics["mse_oracle"],
                    "mse_router": future_metrics["mse_router"],
                    "gain_recovery": (
                        route_gain / oracle_gain if abs(oracle_gain) > 1e-12 else None
                    ),
                    "memory_on_ratio": future_metrics["memory_on_ratio"],
                    "positive_use_precision": future_metrics["positive_use_precision"],
                    "harmful_use_rate": future_metrics["harmful_use_rate"],
                    "mean_realized_utility": future_metrics["mean_realized_utility"],
                    "oracle_memory_on_ratio": future_metrics["oracle_memory_on_ratio"],
                    "utility_pearson": future_corr["utility_pearson"],
                    "utility_spearman": future_corr["utility_spearman"],
                    "utility_per_sample_pearson": future_corr["utility_per_sample_pearson"],
                    "best_prototype_top1_match": top1,
                    "regret": future_metrics["mse_router"] - future_metrics["mse_oracle"],
                    "construction_validation_mse_off": val_metrics["mse_off"],
                    "construction_validation_mse_oracle": val_metrics["mse_oracle"],
                    "construction_validation_mse_router": val_metrics["mse_router"],
                    "construction_gain_recovery": (
                        val_route_gain / val_gain if abs(val_gain) > 1e-12 else None
                    ),
                    "construction_memory_on_ratio": val_metrics["memory_on_ratio"],
                    "construction_positive_use_precision": val_metrics["positive_use_precision"],
                    "construction_harmful_use_rate": val_metrics["harmful_use_rate"],
                    "construction_mean_realized_utility": val_metrics["mean_realized_utility"],
                    "probe_train_samples": probe_meta.get("train_samples"),
                    "probe_validation_samples": probe_meta.get("validation_samples"),
                    "probe_fit": probe_meta.get("fit"),
                    "probe_best_epoch": probe_meta.get("best_epoch"),
                    "probe_validation_loss": probe_meta.get("validation_loss_standardized"),
                }
                summary_rows.append(row)
                def append_rows(prediction, correction_part, utility_part, part_samples, split_name):
                    metrics = self._observable_action_metrics(
                        correction_part, additive_values, utility_part, prediction
                    )
                    for idx in range(len(part_samples)):
                        sample_rows.append(
                            {
                                "sample_idx": int(part_samples[idx]["sample_idx"]),
                                "split": split_name,
                                "state": state,
                                "probe": probe,
                                "selected_action": int(metrics["actions"][idx].item()),
                                "oracle_action": int(metrics["oracle_actions"][idx].item()),
                                "predicted_max_utility": float(prediction[idx].max().item()),
                                "realized_utility": float(metrics["selected_utility"][idx].item()),
                                "l_off": float(correction_part[idx].square().mean().item()),
                                "l_oracle": float(
                                    correction_part[idx].square().mean().item()
                                    - max(0.0, utility_part[idx].max().item())
                                ),
                            }
                        )
                append_rows(
                    val_pred,
                    validation_correction,
                    validation_utility,
                    samples[train_end:split],
                    "construction_validation",
                )
                append_rows(
                    future_pred,
                    correction[split:],
                    utility[split:],
                    samples[split:],
                    "future",
                )
            del raw_features, features
        future_official = float(finite_official.mean().item()) if finite_official.numel() else None
        return {
            "semantics": "observable_state_utility_predictability_v1",
            "status": "ok",
            "baseline": {
                "mse_off_future": float(baseline_off.mean().item()),
                "mse_current_future": future_official,
                "mse_additive_oracle_future": float(oracle_future["mse_oracle"]),
                "additive_oracle_gain_future": float(oracle_future["oracle_gain"]),
                "n_samples_after_bank_full": n_samples,
                "n_construction": split,
                "n_future": n_samples - split,
                "n_construction_probe_train": train_end,
                "n_construction_probe_validation": split - train_end,
                "prototype_count": n_prototypes,
            },
            "summary_rows": summary_rows,
            "feature_info": feature_info,
            "sample_rows": sample_rows,
            "notes": {
                "formal_inference_unchanged": True,
                "utility_definition": "U_ij = L_off_i - MSE(Y_ref_i + v_j, Y_gt_i)",
                "construction_future_split": "first half construction, second half future",
                "probe_split": "first 80 percent construction train, final 20 percent construction validation",
                "future_gt_usage": "future GT is used only for utility evaluation and metrics",
                "frequency_aware_state": "skipped because no stable pre-modulation frequency feature is exposed without changing inference",
                "q_pre_location": "tta/tpa_memory.py:TPAPrototypeAdapter._get_query_with_pre, query_pre = self.query_net(combined)",
            },
        }

    def _prototype_representation_report(self):
        """Fit/evaluate additive and affine shadow representations."""
        if not self.prototype_representation_samples:
            return {
                "semantics": "online_memory_representation_upper_bound_v1",
                "status": "no_samples_after_bank_full",
            }
        samples = sorted(
            self.prototype_representation_samples,
            key=lambda item: int(item["sample_idx"]),
        )
        y_base = torch.stack([item["y_base"] for item in samples]).float()
        correction = torch.stack(
            [item["correction"] for item in samples]
        ).float()
        queries = torch.stack([item["query"] for item in samples]).float()
        n_samples = int(correction.shape[0])
        split = n_samples // 2
        if split <= 0 or n_samples - split <= 0:
            return {
                "semantics": "online_memory_representation_upper_bound_v1",
                "status": "insufficient_samples_for_temporal_split",
                "n_samples": n_samples,
            }
        construction_base = y_base[:split]
        construction_correction = correction[:split]
        future_base = y_base[split:]
        future_correction = correction[split:]
        n_prototypes = min(16, split)
        from sklearn.cluster import MiniBatchKMeans

        import numpy as np

        construction_array = (
            construction_correction.reshape(split, -1).numpy().astype(np.float32)
        )
        kmeans = MiniBatchKMeans(
            n_clusters=n_prototypes,
            random_state=0,
            batch_size=min(512, split),
            n_init=1,
            max_iter=20,
        )
        initial_assignment = torch.from_numpy(
            kmeans.fit_predict(construction_array)
        ).long()
        additive_values = torch.from_numpy(
            kmeans.cluster_centers_.astype(np.float32)
        ).reshape(n_prototypes, correction.shape[1], correction.shape[2])
        affine_a, affine_b, affine_assignment = self._representation_affine_fit(
            construction_base,
            construction_correction,
            initial_assignment,
            n_prototypes,
        )
        construction_eval = self._representation_evaluate(
            construction_base,
            construction_correction,
            additive_values,
            affine_a,
            affine_b,
        )
        future_eval = self._representation_evaluate(
            future_base,
            future_correction,
            additive_values,
            affine_a,
            affine_b,
        )
        query_norm = queries.reshape(n_samples, -1).norm(dim=1)
        params = []
        construction_counts = torch.bincount(
            affine_assignment, minlength=n_prototypes
        )
        for prototype in range(n_prototypes):
            value = additive_values[prototype]
            params.append(
                {
                    "prototype_id": prototype + 1,
                    "construction_count": int(construction_counts[prototype].item()),
                    "additive_value_rms": float(value.square().mean().sqrt().item()),
                    "additive_value_max_abs": float(value.abs().max().item()),
                    "a_mean": float(affine_a[prototype].mean().item()),
                    "a_std": float(affine_a[prototype].std().item()),
                    "a_max_abs": float(affine_a[prototype].abs().max().item()),
                    "b_rms": float(affine_b[prototype].square().mean().sqrt().item()),
                }
            )
        usage = []
        for prototype in range(n_prototypes):
            usage.append(
                {
                    "prototype_id": prototype + 1,
                    "construction_count_additive": int(
                        construction_eval["prototype_counts_additive"][prototype]
                    ),
                    "future_count_additive": int(
                        future_eval["prototype_counts_additive"][prototype]
                    ),
                    "construction_count_affine": int(
                        construction_eval["prototype_counts_affine"][prototype]
                    ),
                    "future_count_affine": int(
                        future_eval["prototype_counts_affine"][prototype]
                    ),
                }
            )
        summary = {
            "semantics": "online_memory_representation_upper_bound_v1",
            "status": "ok",
            "n_samples_after_bank_full": n_samples,
            "n_construction": split,
            "n_future": n_samples - split,
            "prototype_count": n_prototypes,
            "mse_off_construction": float(
                construction_eval["mse_off"]
            ),
            "mse_additive_oracle_construction": float(
                construction_eval["mse_oracle"]
            ),
            "mse_affine_oracle_construction": float(
                construction_eval["mse_affine_oracle"]
            ),
            "mse_off_future": float(future_eval["mse_off"]),
            "mse_additive_oracle_future": float(future_eval["mse_oracle"]),
            "mse_affine_oracle_future": float(
                future_eval["mse_affine_oracle"]
            ),
            "gain_additive_future": float(
                future_eval["mse_off"] - future_eval["mse_oracle"]
            ),
            "gain_affine_future": float(
                future_eval["mse_off"] - future_eval["mse_affine_oracle"]
            ),
            "affine_vs_additive_future": float(
                future_eval["mse_oracle"] - future_eval["mse_affine_oracle"]
            ),
            "additive_oracle_off_ratio_construction": float(
                construction_eval["off_ratio_additive"]
            ),
            "affine_oracle_off_ratio_construction": float(
                construction_eval["off_ratio_affine"]
            ),
            "additive_oracle_off_ratio_future": float(
                future_eval["off_ratio_additive"]
            ),
            "affine_oracle_off_ratio_future": float(
                future_eval["off_ratio_affine"]
            ),
            "construction_affine_mse": float(
                (
                    construction_correction
                    - (
                        construction_base.unsqueeze(1)
                        * affine_a.unsqueeze(0)
                        + affine_b.unsqueeze(0)
                    ).gather(
                        1,
                        affine_assignment.view(-1, 1, 1, 1).expand(
                            -1, 1, correction.shape[1], correction.shape[2]
                        ),
                    ).squeeze(1)
                ).square().mean().item()
            ),
            "construction_additive_mse": float(
                (
                    construction_correction
                    - additive_values[initial_assignment]
                ).square().mean().item()
            ),
            "affine_a_mean": float(affine_a.mean().item()),
            "affine_a_std": float(affine_a.std().item()),
            "affine_a_max_abs": float(affine_a.abs().max().item()),
            "affine_b_rms": float(affine_b.square().mean().sqrt().item()),
            "additive_value_rms_mean": float(
                additive_values.square().mean(dim=(1, 2)).sqrt().mean().item()
            ),
            "query_norm_mean": float(query_norm.mean().item()),
            "query_norm_std": float(query_norm.std().item()),
        }
        alignment = self._prototype_correction_query_alignment_report(
            y_base=y_base,
            correction=correction,
            queries=queries,
            additive_values=additive_values,
            official_mse=torch.stack(
                [
                    torch.tensor(
                        item.get("official_mse"),
                        dtype=torch.float32,
                    )
                    if item.get("official_mse") is not None
                    else torch.tensor(float("nan"), dtype=torch.float32)
                    for item in samples
                ]
            ),
        )
        return {
            "semantics": "online_memory_representation_upper_bound_v1",
            "status": "ok",
            "summary": summary,
            "usage": usage,
            "params": params,
            "alignment": alignment,
        }

    @staticmethod
    def _temporal_rank_correlation(x, y):
        """Pearson/Spearman correlation for two finite one-dimensional arrays."""
        import numpy as np

        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if x.size == 0 or y.size != x.size:
            return None, None
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return None, None
        def corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            denom = np.sqrt(np.dot(a, a) * np.dot(b, b))
            return float(np.dot(a, b) / denom) if denom > 1e-12 else None
        pearson = corr(x, y)
        order_x = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort")
        order_y = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort")
        spearman = corr(order_x.astype(np.float64), order_y.astype(np.float64))
        return pearson, spearman

    @staticmethod
    def _temporal_route_metrics(correction, additive_values, utility, actions):
        """Metrics for a delayed action, including natural OFF abstention."""
        selected = torch.zeros_like(correction)
        used = actions.gt(0)
        if bool(used.any()):
            selected[used] = additive_values[actions[used] - 1]
        mse = (correction - selected).square().mean(dim=(1, 2))
        selected_utility = torch.zeros(actions.shape[0], dtype=torch.float32)
        if bool(used.any()):
            selected_utility[used] = utility[used, actions[used] - 1]
        on_count = int(used.sum().item())
        return {
            "mse": float(mse.mean().item()) if mse.numel() else None,
            "on_ratio": float(used.float().mean().item()) if actions.numel() else None,
            "positive_precision": (
                float((selected_utility[used] > 0).float().mean().item())
                if on_count else None
            ),
            "harmful_rate": (
                float((selected_utility[used] < 0).float().mean().item())
                if on_count else None
            ),
            "mean_realized_utility": float(selected_utility.mean().item())
            if selected_utility.numel() else None,
            "positive_realized_utility_ratio": (
                float((selected_utility > 0).float().mean().item())
                if selected_utility.numel() else None
            ),
        }

    def _prototype_temporal_correction_persistence_report(self):
        """Diagnose persistence and delayed reuse of construction-fitted corrections.

        This is a shadow-only report.  It never changes the formal query,
        retrieval, frequency adapter, or online bank.  Construction samples
        fit an additive K=16 bank; all temporal actions are evaluated only on
        future samples using labels that would have arrived by the current
        raw sample index.
        """
        if not self.prototype_representation_samples:
            return {
                "semantics": "temporal_correction_persistence_v1",
                "status": "no_samples_after_bank_full",
            }
        samples = sorted(
            self.prototype_representation_samples,
            key=lambda item: int(item["sample_idx"]),
        )
        correction = torch.stack([item["correction"] for item in samples]).float()
        sample_ids = __import__("numpy").asarray(
            [int(item["sample_idx"]) for item in samples], dtype="int64"
        )
        n_samples = int(correction.shape[0])
        split = n_samples // 2
        if split <= 1 or n_samples - split <= 0:
            return {
                "semantics": "temporal_correction_persistence_v1",
                "status": "insufficient_samples_for_temporal_split",
                "n_samples": n_samples,
            }
        import numpy as np
        from collections import Counter
        from sklearn.cluster import MiniBatchKMeans

        construction_array = correction[:split].reshape(split, -1).numpy().astype(np.float32)
        n_prototypes = min(16, split)
        kmeans = MiniBatchKMeans(
            n_clusters=n_prototypes,
            random_state=0,
            batch_size=min(512, split),
            n_init=1,
            max_iter=20,
        )
        kmeans.fit(construction_array)
        additive_values = torch.from_numpy(
            kmeans.cluster_centers_.astype(np.float32)
        ).reshape(n_prototypes, correction.shape[1], correction.shape[2])
        utility = self._observable_utility_matrix(correction, additive_values)
        best_utility, best_index = utility.max(dim=1)
        oracle_action = torch.where(
            best_utility > 0,
            best_index + 1,
            torch.zeros_like(best_index),
        )

        diffs = np.diff(sample_ids)
        positive_diffs = [int(x) for x in diffs.tolist() if int(x) > 0]
        stride = int(Counter(positive_diffs).most_common(1)[0][0]) if positive_diffs else 1
        raw_horizon = int(self.cfg.DATA.PRED_LEN)
        # The actual delayed-label rule is cur_step >= start + PRED_LEN.
        # For collected batch starts, choose the last observed record whose
        # raw start is at least PRED_LEN behind the current record.
        def history_index(current_index, lag_raw):
            if current_index <= 0:
                return None
            target = int(sample_ids[current_index] - int(lag_raw))
            j = int(np.searchsorted(sample_ids[:current_index], target, side="right") - 1)
            return j if j >= 0 else None

        future_indices = list(range(split, n_samples))
        delayed_pairs = []
        for i in future_indices:
            j = history_index(i, raw_horizon)
            if j is not None:
                delayed_pairs.append((i, j))

        def action_from_row(row):
            value, index = row.max(dim=0)
            return int(index.item() + 1) if float(value.item()) > 0 else 0

        def evaluate_pairs(pairs, action_kind, window=None):
            if not pairs:
                return {
                    "pair_count": 0,
                    "mse": None,
                    "gain_vs_off": None,
                    "on_ratio": None,
                    "positive_precision": None,
                    "harmful_rate": None,
                    "mean_realized_utility": None,
                    "positive_realized_utility_ratio": None,
                }
            actions = []
            current_rows = []
            for i, j in pairs:
                if action_kind == "last":
                    action = action_from_row(utility[j])
                else:
                    begin = max(0, j - int(window) + 1)
                    mean_utility = utility[begin : j + 1].mean(dim=0)
                    action = action_from_row(mean_utility)
                actions.append(action)
                current_rows.append(i)
            current_idx = torch.tensor(current_rows, dtype=torch.long)
            action_tensor = torch.tensor(actions, dtype=torch.long)
            metrics = self._temporal_route_metrics(
                correction[current_idx], additive_values, utility[current_idx], action_tensor
            )
            off = correction[current_idx].square().mean(dim=(1, 2)).mean().item()
            metrics.update({
                "pair_count": len(pairs),
                "gain_vs_off": float(off - metrics["mse"]) if metrics["mse"] is not None else None,
            })
            return metrics

        # Utility-vector and best-slot persistence at requested raw lags.  The
        # nearest collected sample at/before t-lag is used, so no stride or
        # horizon assumption is hidden in the statistic.
        requested_lags = [1, 4, 8, 16, max(1, raw_horizon // 4),
                          max(1, raw_horizon // 2), raw_horizon]
        requested_lags = list(dict.fromkeys(requested_lags))
        by_lag = []
        for lag in requested_lags:
            pairs = []
            for i in future_indices:
                j = history_index(i, lag)
                if j is not None:
                    pairs.append((i, j))
            if pairs:
                current = utility[[i for i, _ in pairs]]
                history = utility[[j for _, j in pairs]]
                best_match = (oracle_action[[i for i, _ in pairs]] == oracle_action[[j for _, j in pairs]]).float()
                pearsons, spearmans, realized = [], [], []
                for row_i, row_j, (i, j) in zip(current, history, pairs):
                    p, sp = self._temporal_rank_correlation(row_i.numpy(), row_j.numpy())
                    if p is not None:
                        pearsons.append(p)
                    if sp is not None:
                        spearmans.append(sp)
                    action = int(oracle_action[j].item())
                    realized.append(float(utility[i][action - 1].item()) if action > 0 else 0.0)
                current_gap = [int(sample_ids[i] - sample_ids[j]) for i, j in pairs]
                by_lag.append({
                    "lag": int(lag),
                    "lag_unit": "raw_sample_steps",
                    "pair_count": len(pairs),
                    "best_slot_persistence": float(best_match.mean().item()),
                    "utility_pearson": float(np.mean(pearsons)) if pearsons else None,
                    "utility_spearman": float(np.mean(spearmans)) if spearmans else None,
                    "historical_best_positive_ratio": float(np.mean([utility[j].max().item() > 0 for _, j in pairs])),
                    "historical_best_realized_utility_mean": float(np.mean(realized)),
                    "historical_best_realized_utility_median": float(np.median(realized)),
                    "historical_best_realized_positive_ratio": float(np.mean(np.asarray(realized) > 0)),
                    "historical_best_realized_harmful_ratio": float(np.mean(np.asarray(realized) < 0)),
                    "mean_observed_gap": float(np.mean(current_gap)),
                    "median_observed_gap": float(np.median(current_gap)),
                })
            else:
                by_lag.append({
                    "lag": int(lag), "lag_unit": "raw_sample_steps", "pair_count": 0,
                    "best_slot_persistence": None, "utility_pearson": None,
                    "utility_spearman": None, "historical_best_positive_ratio": None,
                    "historical_best_realized_utility_mean": None,
                    "historical_best_realized_utility_median": None,
                    "historical_best_realized_positive_ratio": None,
                    "historical_best_realized_harmful_ratio": None,
                    "mean_observed_gap": None, "median_observed_gap": None,
                })

        delayed_last = evaluate_pairs(delayed_pairs, "last")
        recent_windows = [1, 4, 8, 16]
        delayed_recent = {
            str(window): evaluate_pairs(delayed_pairs, "recent", window=window)
            for window in recent_windows
        }
        default_recent_window = 16

        off_future = float(correction[split:].square().mean().item())
        oracle_future = float(
            self._observable_route_mse(correction[split:], additive_values, oracle_action[split:]).mean().item()
        )
        official = torch.tensor(
            [item.get("official_mse") if item.get("official_mse") is not None else float("nan") for item in samples],
            dtype=torch.float32,
        )
        finite_current = official[split:][torch.isfinite(official[split:])]
        current_mse = float(finite_current.mean().item()) if finite_current.numel() else None

        # Segment lengths of the oracle best-slot trajectory (0 denotes OFF).
        trajectory = oracle_action[split:].tolist()
        segments = []
        if trajectory:
            start = 0
            for pos in range(1, len(trajectory) + 1):
                if pos == len(trajectory) or trajectory[pos] != trajectory[start]:
                    first_id = int(sample_ids[split + start])
                    last_id = int(sample_ids[split + pos - 1])
                    segments.append({
                        "prototype_id": int(trajectory[start]),
                        "length_records": int(pos - start),
                        "length_raw_steps": int(last_id - first_id + stride),
                    })
                    start = pos
        raw_lengths = np.asarray([x["length_raw_steps"] for x in segments], dtype=np.float64)
        record_lengths = np.asarray([x["length_records"] for x in segments], dtype=np.float64)
        segment_stats = {
            "segment_count": int(len(segments)),
            "mean_length_records": float(record_lengths.mean()) if len(record_lengths) else None,
            "median_length_records": float(np.median(record_lengths)) if len(record_lengths) else None,
            "max_length_records": int(record_lengths.max()) if len(record_lengths) else None,
            "mean_length_raw_steps": float(raw_lengths.mean()) if len(raw_lengths) else None,
            "median_length_raw_steps": float(np.median(raw_lengths)) if len(raw_lengths) else None,
            "max_length_raw_steps": int(raw_lengths.max()) if len(raw_lengths) else None,
            "mean_length_over_d_label": (float(raw_lengths.mean() / raw_horizon) if len(raw_lengths) and raw_horizon > 0 else None),
            "median_length_over_d_label": (float(np.median(raw_lengths) / raw_horizon) if len(raw_lengths) and raw_horizon > 0 else None),
            "max_length_over_d_label": (float(raw_lengths.max() / raw_horizon) if len(raw_lengths) and raw_horizon > 0 else None),
            "segments": segments,
        }
        return {
            "semantics": "temporal_correction_persistence_v1",
            "status": "ok",
            "split": "first half construction, second half future; additive values fit on construction only",
            "baseline": {
                "mse_off_future": off_future,
                "mse_current_q_future": current_mse,
                "mse_additive_oracle_future": oracle_future,
                "gain_additive_oracle_future": float(off_future - oracle_future),
                "n_samples_after_bank_full": n_samples,
                "n_construction": split,
                "n_future": n_samples - split,
                "n_delayed_eval": int(len(delayed_pairs)),
                "delayed_coverage": float(len(delayed_pairs) / max(1, len(future_indices))),
                "prototype_count": n_prototypes,
            },
            "delay": {
                "label_rule": "_adapt_with_full_ground_truth_if_available: cur_step >= prediction_start + DATA.PRED_LEN",
                "d_label_raw_steps": raw_horizon,
                "sample_stride_raw_steps": stride,
                "period_from_observed_stride": max(0, stride - 1),
                "nominal_delay_records": int(np.ceil(raw_horizon / max(1, stride))),
                "observed_delay_gap_mean": float(np.mean([sample_ids[i] - sample_ids[j] for i, j in delayed_pairs])) if delayed_pairs else None,
                "observed_delay_gap_median": float(np.median([sample_ids[i] - sample_ids[j] for i, j in delayed_pairs])) if delayed_pairs else None,
                "mapping": "history is the latest collected batch start <= current_start - d_label; no future labels are used",
            },
            "delayed_last_mode": delayed_last,
            "delayed_recent_utility": {
                "default_window": default_recent_window,
                "by_window": delayed_recent,
            },
            "by_lag": by_lag,
            "mode_segments": segment_stats,
            "notes": {
                "utility_definition": "U_ij = L_off_i - MSE(Y_ref_i + v_j, Y_gt_i)",
                "oracle_action": "argmax(U_i) if max(U_i)>0 else OFF",
                "delayed_actions": "last labeled best slot or mean utility over labeled recent history, with the same positive-only abstention",
                "current_q_metric": "official shadow_with_online MSE on the same future half",
                "formal_inference_unchanged": True,
                "future_ground_truth_usage": "only diagnostic utility/evaluation; delayed routes use only records satisfying d_label",
            },
        }

    def _report(self):
        super()._report()
        os.makedirs(self.cfg.RESULT_DIR, exist_ok=True)
        if self.static_source_mode != "none":
            static_path = os.path.join(
                self.cfg.RESULT_DIR,
                f"{self.save_name}-static-source-diagnostics.json",
            )
            with open(static_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._static_counterfactual_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.cfg.TTA.TPA.QUERY_DIAGNOSTIC_ENABLED:
            query_path = os.path.join(
                self.cfg.RESULT_DIR,
                f"{self.save_name}-query-diagnostics.json",
            )
            with open(query_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._query_diagnostics_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.oracle_memory_diagnostic_enabled:
            oracle_path = os.path.join(
                self.cfg.RESULT_DIR,
                f"{self.save_name}-oracle-sample-diagnostics.json",
            )
            with open(oracle_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "semantics": "sample_level_single_online_prototype_oracle_v1",
                        "samples": self.oracle_sample_diagnostics,
                    },
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.observable_state_utility_diagnostic_enabled:
            observable_path = os.path.join(
                self.cfg.RESULT_DIR,
                "observable-state-utility-diagnostics.json",
            )
            with open(observable_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._prototype_observable_state_utility_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.temporal_correction_persistence_diagnostic_enabled:
            temporal_path = os.path.join(
                self.cfg.RESULT_DIR,
                "temporal-correction-persistence-diagnostics.json",
            )
            with open(temporal_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._prototype_temporal_correction_persistence_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.period_partial_correction_diagnostic_enabled:
            period_path = os.path.join(
                self.cfg.RESULT_DIR,
                "period-partial-prototype-selection-diagnostics.json",
            )
            with open(period_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._period_partial_correction_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.prototype_representation_diagnostic_enabled:
            representation_path = os.path.join(
                self.cfg.RESULT_DIR,
                "prototype-representation-diagnostics.json",
            )
            with open(representation_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._prototype_representation_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        if self.shadow_frequency_enabled:
            shadow_path = os.path.join(
                self.cfg.RESULT_DIR,
                f"{self.save_name}-shadow-frequency-diagnostics.json",
            )
            with open(shadow_path, "w", encoding="utf-8") as file:
                json.dump(
                    self._shadow_report(),
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
        history_path = os.path.join(
            self.cfg.RESULT_DIR, f"{self.save_name}-prototype-updates.json"
        )
        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(
                self.tpa_memory.update_history,
                file,
                ensure_ascii=False,
                indent=2,
            )
        if self.cfg.TTA.TPA.SAVE_STATE:
            state_path = os.path.join(
                self.cfg.RESULT_DIR, f"{self.save_name}-prototype-state.pt"
            )
            state = {
                "adapter": self.cali.out_cali.state_dict(),
                "memory": self.tpa_memory.state_dict(),
            }
            if self.shadow_frequency_enabled:
                state["shadow_frequency_adapter"] = (
                    self.shadow_frequency_adapter.state_dict()
                )
            torch.save(state, state_path)


def build_adapter(cfg, model, norm_module=None):
    return Adapter(cfg, model, norm_module=norm_module)
