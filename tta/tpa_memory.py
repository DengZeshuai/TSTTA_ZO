"""Online prototype memory used by TPA.

This module is intentionally independent from the CoBA runner.  It adds a
protected source bank, a replaceable online bank, a diverse delayed-label
anchor buffer, and replay-based prototype admission.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from tta.tta_dual_utils.GCM import CoBA_TF_Adapter


@dataclass
class AnchorRecord:
    """A lightweight replay item, with optional input history for rebase."""

    sample_id: int
    query: torch.Tensor
    y_base: torch.Tensor
    y_gt: torch.Tensor
    source_delta: torch.Tensor
    base_error: float
    frequency_delta: Optional[torch.Tensor] = None
    # Optional raw history retained for shadow frequency-adapter rebase.
    # Older checkpoints omit this field and fall back to cached deltas.
    enc_history: Optional[torch.Tensor] = None

    def state_dict(self) -> Dict:
        return {
            "sample_id": self.sample_id,
            "query": self.query,
            "y_base": self.y_base,
            "y_gt": self.y_gt,
            "source_delta": self.source_delta,
            "frequency_delta": (
                self.frequency_delta
                if self.frequency_delta is not None
                else torch.zeros_like(self.y_base)
            ),
            "enc_history": self.enc_history,
            "base_error": self.base_error,
        }

    @classmethod
    def from_state_dict(cls, state: Dict) -> "AnchorRecord":
        # ``adapter_delta`` is the field name used by pre-V4 checkpoints.
        # Keep accepting it while all newly written states use the explicit
        # stable source-relative ``source_delta`` name.
        source_delta = state.get("source_delta")
        if source_delta is None:
            source_delta = state["adapter_delta"]
        return cls(
            sample_id=int(state["sample_id"]),
            query=state["query"].cpu(),
            y_base=state["y_base"].cpu(),
            y_gt=state["y_gt"].cpu(),
            source_delta=source_delta.cpu(),
            base_error=float(state["base_error"]),
            frequency_delta=state.get(
                "frequency_delta", torch.zeros_like(state["y_base"])
            ).cpu(),
            enc_history=(
                state["enc_history"].cpu()
                if state.get("enc_history") is not None
                else None
            ),
        )


class DiverseOnlineAnchorBuffer:
    """Keep diverse test-time anchors with nearest-pair competition.

    When the capacity is exceeded, the globally nearest pair in normalized
    query space competes.  The easier sample (smaller base-model error) is
    removed; an exact tie removes the older sample.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Anchor capacity must be positive.")
        self.capacity = int(capacity)
        self.records: List[AnchorRecord] = []

    def __len__(self) -> int:
        return len(self.records)

    def _nearest_pair(self) -> Tuple[int, int]:
        if len(self.records) < 2:
            raise RuntimeError("At least two records are required.")
        flat_queries = torch.stack(
            [record.query.float().reshape(-1) for record in self.records], dim=0
        )
        distances = torch.cdist(flat_queries, flat_queries, p=2)
        distances.fill_diagonal_(float("inf"))
        flat_index = int(torch.argmin(distances).item())
        n_records = distances.shape[0]
        first, second = divmod(flat_index, n_records)
        return (first, second) if first < second else (second, first)

    def add(self, record: AnchorRecord) -> Optional[int]:
        self.records.append(record)
        if len(self.records) <= self.capacity:
            return None

        first, second = self._nearest_pair()
        first_record = self.records[first]
        second_record = self.records[second]
        if first_record.base_error < second_record.base_error:
            remove_index = first
        elif second_record.base_error < first_record.base_error:
            remove_index = second
        else:
            remove_index = (
                first
                if first_record.sample_id < second_record.sample_id
                else second
            )
        return self.records.pop(remove_index).sample_id

    def state_dict(self) -> Dict:
        return {
            "capacity": self.capacity,
            "records": [record.state_dict() for record in self.records],
        }

    def load_state_dict(self, state: Dict) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError(
                f"Anchor capacity mismatch: {state['capacity']} != {self.capacity}"
            )
        self.records = [
            AnchorRecord.from_state_dict(item) for item in state["records"]
        ]


@dataclass
class UtilityRoutingSupport:
    """One delayed-label query address for a single target variable."""

    key: torch.Tensor
    label: int
    sample_id: int

    def state_dict(self) -> Dict:
        return {
            "key": self.key,
            "label": int(self.label),
            "sample_id": int(self.sample_id),
        }

    @classmethod
    def from_state_dict(cls, state: Dict) -> "UtilityRoutingSupport":
        return cls(
            key=state["key"].cpu(),
            label=int(state["label"]),
            sample_id=int(state["sample_id"]),
        )


class UtilityRoutingMemory:
    """Fixed-capacity 1-NN routing memory built from delayed labels."""

    def __init__(self, n_var: int, feature_dim: int, capacity: int):
        if n_var <= 0 or feature_dim <= 0:
            raise ValueError("Utility routing dimensions must be positive.")
        if capacity <= 0:
            raise ValueError("Utility routing capacity must be positive.")
        self.n_var = int(n_var)
        self.feature_dim = int(feature_dim)
        self.capacity = int(capacity)
        self.supports: List[List[UtilityRoutingSupport]] = [
            [] for _ in range(self.n_var)
        ]

    def __len__(self) -> int:
        return max((len(items) for items in self.supports), default=0)

    @staticmethod
    def _remove_redundant_support(
        supports: List[UtilityRoutingSupport],
    ) -> None:
        if len(supports) <= 1:
            return
        keys = F.normalize(
            torch.stack([item.key.float() for item in supports]), p=2, dim=-1
        )
        labels = torch.tensor(
            [item.label for item in supports], dtype=torch.long
        )
        similarity = keys @ keys.transpose(0, 1)
        same_label = labels[:, None].eq(labels[None, :])
        same_label.fill_diagonal_(False)
        similarity.masked_fill_(~same_label, -float("inf"))
        flat_index = int(torch.argmax(similarity).item())
        flat_similarity = similarity.flatten()[flat_index]
        if torch.isfinite(flat_similarity):
            first, second = divmod(flat_index, len(supports))
            remove_index = (
                first
                if supports[first].sample_id > supports[second].sample_id
                else second
            )
        else:
            remove_index = min(
                range(len(supports)), key=lambda index: supports[index].sample_id
            )
        supports.pop(remove_index)

    @torch.no_grad()
    def add(
        self,
        query: torch.Tensor,
        labels: torch.Tensor,
        sample_ids: Sequence[int],
    ) -> None:
        if query.ndim != 3 or labels.ndim != 2:
            raise ValueError("Expected query [B,V,D] and labels [B,V].")
        if query.shape[:2] != labels.shape or query.shape[2] != self.feature_dim:
            raise ValueError("Utility routing query/label shape mismatch.")
        if query.shape[1] != self.n_var or len(sample_ids) != query.shape[0]:
            raise ValueError("Utility routing variable or sample-id mismatch.")
        query = F.normalize(query.detach().float().cpu(), p=2, dim=-1)
        labels = labels.detach().long().cpu()
        for batch_index, sample_id in enumerate(sample_ids):
            for variable in range(self.n_var):
                supports = self.supports[variable]
                supports.append(
                    UtilityRoutingSupport(
                        key=query[batch_index, variable].clone(),
                        label=int(labels[batch_index, variable].item()),
                        sample_id=int(sample_id),
                    )
                )
                if len(supports) > self.capacity:
                    self._remove_redundant_support(supports)

    @torch.no_grad()
    def predict(
        self,
        query: torch.Tensor,
        online_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if query.ndim != 3 or query.shape[1:] != (self.n_var, self.feature_dim):
            raise ValueError("Utility routing query shape mismatch.")
        batch_size = query.shape[0]
        device = query.device
        labels = torch.full(
            (batch_size, self.n_var), -1, dtype=torch.long, device=device
        )
        similarities = torch.zeros(
            batch_size, self.n_var, dtype=query.dtype, device=device
        )
        used = torch.zeros(
            batch_size, self.n_var, dtype=torch.bool, device=device
        )
        query = F.normalize(query, p=2, dim=-1)
        online_valid = online_valid.to(device=device)
        for variable, supports in enumerate(self.supports):
            if not supports:
                continue
            keys = F.normalize(
                torch.stack([item.key for item in supports]).to(device),
                p=2,
                dim=-1,
            )
            support_labels = torch.tensor(
                [item.label for item in supports],
                dtype=torch.long,
                device=device,
            )
            support_valid = (support_labels < 0) | online_valid[
                support_labels.clamp_min(0)
            ]
            cosine = query[:, variable] @ keys.transpose(0, 1)
            cosine.masked_fill_(~support_valid.unsqueeze(0), -float("inf"))
            best_similarity, best_index = cosine.max(dim=-1)
            has_support = torch.isfinite(best_similarity)
            labels[:, variable] = torch.where(
                has_support, support_labels[best_index], labels[:, variable]
            )
            similarities[:, variable] = torch.where(
                has_support, best_similarity, similarities[:, variable]
            )
            used[:, variable] = has_support
        return labels, similarities, used

    def invalidate_slot(self, slot: int) -> None:
        for variable in range(self.n_var):
            self.supports[variable] = [
                item
                for item in self.supports[variable]
                if item.label != int(slot)
            ]

    def state_dict(self) -> Dict:
        return {
            "n_var": self.n_var,
            "feature_dim": self.feature_dim,
            "capacity": self.capacity,
            "supports": [
                [item.state_dict() for item in variable_supports]
                for variable_supports in self.supports
            ],
        }

    def load_state_dict(self, state: Dict) -> None:
        expected = (self.n_var, self.feature_dim, self.capacity)
        actual = (
            int(state["n_var"]),
            int(state["feature_dim"]),
            int(state["capacity"]),
        )
        if actual != expected:
            raise ValueError(
                f"Utility routing shape mismatch: {actual} != {expected}"
            )
        self.supports = [
            [UtilityRoutingSupport.from_state_dict(item) for item in items]
            for items in state["supports"]
        ]


class TPAPrototypeAdapter(CoBA_TF_Adapter):
    """CoBA frequency adapter plus protected/offline and online prototypes."""

    def __init__(
        self,
        *args,
        n_online: int = 16,
        target_start_idx: int = 0,
        bank_mode: str = "source_online",
        online_gate_enabled: bool = False,
        unified_retrieval_enabled: bool = False,
        utility_routing_enabled: bool = False,
        utility_routing_capacity: int = 128,
        source_gate_enabled: bool = False,
        static_source_mode: str = "none",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if n_online <= 0:
            raise ValueError("The number of online prototype slots must be positive.")
        self.n_online = int(n_online)
        self.target_start_idx = int(target_start_idx)
        if bank_mode not in {"frequency_only", "source_only", "source_online"}:
            raise ValueError(f"Unknown TPA bank mode: {bank_mode}")
        self.bank_mode = bank_mode
        self.online_gate_enabled = bool(online_gate_enabled)
        self.unified_retrieval_enabled = bool(unified_retrieval_enabled)
        if self.unified_retrieval_enabled and self.online_gate_enabled:
            raise ValueError(
                "Unified prototype retrieval does not use the online gate."
            )
        if static_source_mode not in {"none", "source", "base"}:
            raise ValueError(
                f"Unknown static source mode: {static_source_mode}"
            )
        self.static_source_mode = static_source_mode
        # Keep the gate off during offline source pretraining.  TPA enables
        # the requested gate after the source bank has been learned.
        self.source_gate_requested = bool(source_gate_enabled)
        self.source_gate_enabled = False
        self.source_output_enabled = True
        self.utility_routing_enabled = bool(utility_routing_enabled)
        self.utility_router = (
            UtilityRoutingMemory(
                n_var=self.n_var,
                feature_dim=self.feature_dim,
                capacity=utility_routing_capacity,
            )
            if self.utility_routing_enabled
            else None
        )
        self.register_buffer(
            "online_keys",
            torch.zeros(self.n_var, self.n_online, self.feature_dim),
        )
        self.register_buffer(
            "online_values",
            torch.zeros(self.n_var, self.n_online, self.window_len),
        )
        self.register_buffer(
            "online_valid", torch.zeros(self.n_online, dtype=torch.bool)
        )
        self.register_buffer(
            "online_sample_ids",
            torch.full((self.n_online,), -1, dtype=torch.long),
        )

    @property
    def online_count(self) -> int:
        return int(self.online_valid.sum().item())

    def _select_target_channels(
        self, x: torch.Tensor, y_base: torch.Tensor
    ) -> torch.Tensor:
        if x.shape[-1] == self.n_var:
            return x
        end_index = self.target_start_idx + self.n_var
        if end_index > x.shape[-1]:
            raise ValueError(
                "Cannot select forecast target channels from the input: "
                f"[{self.target_start_idx}:{end_index}] for {x.shape[-1]} variables."
            )
        selected = x[..., self.target_start_idx:end_index]
        if selected.shape[-1] != y_base.shape[-1]:
            raise ValueError(
                f"Input/output variable mismatch: {selected.shape[-1]} and "
                f"{y_base.shape[-1]}."
            )
        return selected

    def _get_query(self, x: torch.Tensor, y_base: torch.Tensor) -> torch.Tensor:
        return self._get_query_with_pre(x, y_base)[0]

    def _get_query_with_pre(
        self, x: torch.Tensor, y_base: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return normalized query and its pre-normalization projection.

        The pre-normalization tensor is exposed only to shadow diagnostics;
        the formal retrieval path still receives exactly the same normalized
        query as before.
        """
        selected_x = self._select_target_channels(x, y_base)
        combined = torch.cat([selected_x, y_base], dim=1)
        query_pre = self.query_net(combined)
        return F.normalize(query_pre, p=2, dim=-1), query_pre

    def make_bank(
        self,
        candidate_key: Optional[torch.Tensor] = None,
        candidate_value: Optional[torch.Tensor] = None,
        remove_online_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Build the source and online bank without mutating buffers.

        Legacy inference retrieves source and online banks separately;
        unified inference uses this helper for its single joint softmax.
        """

        keys: List[torch.Tensor] = []
        values: List[torch.Tensor] = []
        if self.bank_mode in {"source_only", "source_online"}:
            keys.append(F.normalize(self.static_keys, p=2, dim=-1))
            values.append(self.static_values)
        valid_slots = torch.nonzero(self.online_valid, as_tuple=False).flatten()
        if remove_online_slot is not None:
            valid_slots = valid_slots[valid_slots != int(remove_online_slot)]
        if self.bank_mode == "source_online" and valid_slots.numel() > 0:
            keys.append(self.online_keys[:, valid_slots])
            values.append(self.online_values[:, valid_slots])
        if (candidate_key is None) != (candidate_value is None):
            raise ValueError("Candidate key and value must be provided together.")
        if candidate_key is not None:
            keys.append(
                F.normalize(candidate_key.to(self.static_keys.device), p=2, dim=-1)
                .unsqueeze(1)
            )
            values.append(candidate_value.to(self.static_values.device).unsqueeze(1))
        if not keys:
            return (
                self.static_keys.new_zeros(self.n_var, 0, self.feature_dim),
                self.static_values.new_zeros(self.n_var, 0, self.window_len),
            )
        return torch.cat(keys, dim=1), torch.cat(values, dim=1)

    def make_online_bank(
        self,
        candidate_key: Optional[torch.Tensor] = None,
        candidate_value: Optional[torch.Tensor] = None,
        remove_online_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build only the target online bank and return its persistent slots."""

        valid_slots = torch.nonzero(self.online_valid, as_tuple=False).flatten()
        if remove_online_slot is not None:
            valid_slots = valid_slots[valid_slots != int(remove_online_slot)]
        keys = self.online_keys[:, valid_slots]
        values = self.online_values[:, valid_slots]
        if (candidate_key is None) != (candidate_value is None):
            raise ValueError("Candidate key and value must be provided together.")
        if candidate_key is not None:
            candidate_key = F.normalize(
                candidate_key.to(self.online_keys.device), p=2, dim=-1
            ).unsqueeze(1)
            candidate_value = candidate_value.to(
                self.online_values.device
            ).unsqueeze(1)
            keys = torch.cat([keys, candidate_key], dim=1)
            values = torch.cat([values, candidate_value], dim=1)
        return keys, values, valid_slots

    def retrieve_from_query(
        self,
        query: torch.Tensor,
        bank_keys: Optional[torch.Tensor] = None,
        bank_values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Retrieve a correction with shape [batch, horizon, variables]."""

        return self.retrieve_from_query_with_similarity(
            query, bank_keys=bank_keys, bank_values=bank_values
        )[0]

    def retrieve_from_query_with_similarity(
        self,
        query: torch.Tensor,
        bank_keys: Optional[torch.Tensor] = None,
        bank_values: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return correction and retrieval-weighted cosine similarity."""

        if bank_keys is None or bank_values is None:
            bank_keys, bank_values = self.make_bank()
        if bank_keys.shape[1] == 0:
            return (
                query.new_zeros(query.shape[0], self.window_len, self.n_var),
                query.new_zeros(query.shape[0], self.n_var),
            )
        similarity = torch.einsum("bvd,vnd->bvn", query, bank_keys)
        weights = F.softmax(self.temperature * similarity, dim=-1)
        correction = torch.einsum("bvn,vnh->bvh", weights, bank_values)
        weighted_similarity = (weights * similarity).sum(dim=-1)
        return correction.permute(0, 2, 1), weighted_similarity

    def apply_online_gate(
        self,
        y_base: torch.Tensor,
        source_delta: torch.Tensor,
        online_delta_raw: torch.Tensor,
        online_similarity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply the fixed cosine-squared and stable-path norm gate.

        All factors are computed per sample and variable.  There is no learned
        parameter or tunable threshold; the tiny epsilon is numerical only.
        """

        if not self.online_gate_enabled:
            ones = torch.ones_like(online_similarity)
            return online_delta_raw, ones, ones, ones

        similarity_factor = F.relu(online_similarity).square()
        safe_prediction = y_base + source_delta
        safe_norm = safe_prediction.square().mean(dim=1).sqrt()
        online_norm = online_delta_raw.square().mean(dim=1).sqrt()
        eps = torch.finfo(online_delta_raw.dtype).eps
        norm_factor = safe_norm / (safe_norm + online_norm + eps)
        online_gate = similarity_factor * norm_factor
        online_delta = online_delta_raw * online_gate.unsqueeze(1)
        return online_delta, online_gate, similarity_factor, norm_factor

    def _frequency_delta(
        self, x: torch.Tensor, y_base: torch.Tensor
    ) -> torch.Tensor:
        selected_x = self._select_target_channels(x, y_base)
        combined = torch.cat([selected_x, y_base], dim=1)
        frequency = torch.fft.rfft(combined, dim=1, norm="ortho")
        if frequency.shape[1] != self.online_freq_r.shape[1]:
            raise ValueError(
                "Frequency length mismatch: "
                f"{frequency.shape[1]} != {self.online_freq_r.shape[1]}."
            )
        real = frequency.real
        imag = frequency.imag
        transformed_real = (
            real * self.online_freq_r
            - imag * self.online_freq_i
            + self.online_bias_r
        )
        transformed_imag = (
            real * self.online_freq_i
            + imag * self.online_freq_r
            + self.online_bias_i
        )
        transformed = torch.complex(transformed_real, transformed_imag)
        time_signal = torch.fft.irfft(
            transformed, n=combined.shape[1], dim=1, norm="ortho"
        )
        correction = time_signal[:, -self.window_len :, :]
        gate = torch.tanh(self.tafas_gating).view(1, 1, -1)
        return gate * correction

    def _source_retrieval(
        self,
        query: torch.Tensor,
        y_base: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Retrieve source correction and its per-sample safety factors."""

        zeros = query.new_zeros(query.shape[0], self.window_len, self.n_var)
        zero_scores = query.new_zeros(query.shape[0], self.n_var)
        if self.bank_mode not in {"source_only", "source_online"}:
            return zeros, {
                "source_delta_raw": zeros,
                "source_similarity": zero_scores,
                "source_gate": zero_scores,
                "source_similarity_factor": zero_scores,
                "source_specificity_factor": zero_scores,
                "source_norm_factor": zero_scores,
            }

        source_keys = F.normalize(self.static_keys, p=2, dim=-1)
        similarity = torch.einsum("bvd,vnd->bvn", query, source_keys)
        weights = F.softmax(self.temperature * similarity, dim=-1)
        raw_bvh = torch.einsum("bvn,vnh->bvh", weights, self.static_values)
        raw_delta = raw_bvh.permute(0, 2, 1)
        weighted_similarity = (weights * similarity).sum(dim=-1)
        max_similarity = similarity.max(dim=-1).values
        n_source = similarity.shape[-1]
        if n_source > 1:
            specificity = (
                n_source * weights.max(dim=-1).values - 1.0
            ) / (n_source - 1.0)
        else:
            specificity = torch.ones_like(max_similarity)
        specificity = specificity.clamp(0.0, 1.0)
        similarity_factor = F.relu(max_similarity).square()
        if y_base is None:
            norm_factor = torch.ones_like(similarity_factor)
        else:
            safe_norm = y_base.square().mean(dim=1).sqrt()
            source_norm = raw_delta.square().mean(dim=1).sqrt()
            eps = torch.finfo(raw_delta.dtype).eps
            norm_factor = safe_norm / (safe_norm + source_norm + eps)
        if self.source_gate_enabled:
            gate = similarity_factor * specificity * norm_factor
        else:
            gate = torch.ones_like(similarity_factor)
        if not self.source_output_enabled:
            gate = torch.zeros_like(gate)
        delta = raw_delta * gate.unsqueeze(1)
        return delta, {
            "source_delta_raw": raw_delta,
            "source_similarity": weighted_similarity,
            "source_gate": gate,
            "source_similarity_factor": similarity_factor,
            "source_specificity_factor": specificity,
            "source_norm_factor": norm_factor,
        }

    def _source_delta(
        self,
        query: torch.Tensor,
        y_base: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._source_retrieval(query, y_base=y_base)[0]

    def _online_delta_raw(
        self, query: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.bank_mode != "source_online":
            return (
                query.new_zeros(query.shape[0], self.window_len, self.n_var),
                query.new_zeros(query.shape[0], self.n_var),
            )
        online_keys, online_values, _ = self.make_online_bank()
        fallback_delta, fallback_similarity = self.retrieve_from_query_with_similarity(
            query,
            bank_keys=online_keys,
            bank_values=online_values,
        )
        if not self.utility_routing_enabled or self.utility_router is None:
            return fallback_delta, fallback_similarity

        route_labels, route_similarity, route_used = self._utility_route_details(
            query
        )
        route_delta_bvh = query.new_zeros(
            query.shape[0], self.n_var, self.window_len
        )
        valid_route = route_used & route_labels.ge(0)
        if valid_route.any():
            safe_labels = route_labels.clamp(0, self.n_online - 1)
            all_values = self.online_values.unsqueeze(0).expand(
                query.shape[0], -1, -1, -1
            )
            gather_index = safe_labels.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, 1, self.window_len
            )
            gathered = all_values.gather(dim=2, index=gather_index).squeeze(2)
            route_delta_bvh = torch.where(
                valid_route.unsqueeze(-1), gathered, route_delta_bvh
            )
        route_delta = route_delta_bvh.permute(0, 2, 1)
        route_delta = torch.where(
            valid_route.unsqueeze(1), route_delta, fallback_delta
        )
        route_similarity = torch.where(
            route_used, route_similarity, fallback_similarity
        )
        no_op = route_used & route_labels.lt(0)
        route_delta = torch.where(
            no_op.unsqueeze(1), torch.zeros_like(route_delta), route_delta
        )
        return route_delta, route_similarity

    @torch.no_grad()
    def _utility_route_details(
        self, query: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            not self.utility_routing_enabled
            or self.utility_router is None
            or self.bank_mode != "source_online"
        ):
            return (
                torch.full(
                    (query.shape[0], self.n_var),
                    -1,
                    dtype=torch.long,
                    device=query.device,
                ),
                query.new_zeros(query.shape[0], self.n_var),
                torch.zeros(
                    query.shape[0], self.n_var, dtype=torch.bool, device=query.device
                ),
            )
        return self.utility_router.predict(query, self.online_valid)

    @torch.no_grad()
    def oracle_online_labels(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
    ) -> torch.Tensor:
        """Choose the best current single online slot or the no-op action."""

        labels = torch.full(
            (query.shape[0], self.n_var), -1, dtype=torch.long, device=query.device
        )
        if self.bank_mode != "source_online" or self.online_count == 0:
            return labels
        online_keys, online_values, valid_slots = self.make_online_bank()
        safe_prediction = y_base + source_delta
        best_loss = (safe_prediction - y_gt).square().mean(dim=1)
        for local_index, slot in enumerate(valid_slots.tolist()):
            raw = online_values[:, local_index, :].unsqueeze(0).expand(
                query.shape[0], -1, -1
            ).permute(0, 2, 1)
            similarity = torch.einsum(
                "bvd,vd->bv", query, online_keys[:, local_index]
            )
            gated, _, _, _ = self.apply_online_gate(
                y_base, source_delta, raw, similarity
            )
            loss = (safe_prediction + gated - y_gt).square().mean(dim=1)
            improve = loss < best_loss
            labels = torch.where(
                improve,
                torch.full_like(labels, int(slot)),
                labels,
            )
            best_loss = torch.where(improve, loss, best_loss)
        return labels

    def forward_with_details(
        self,
        y_base: torch.Tensor,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.online_mode:
            with torch.no_grad():
                query, query_pre = self._get_query_with_pre(x, y_base)
                source_delta, source_details = self._source_retrieval(
                    query, y_base=y_base
                )
                online_delta_raw, online_similarity = self._online_delta_raw(query)
                (
                    online_delta,
                    online_gate,
                    online_similarity_factor,
                    online_norm_factor,
                ) = self.apply_online_gate(
                    y_base,
                    source_delta,
                    online_delta_raw,
                    online_similarity,
                )
            frequency_delta = self._frequency_delta(x, y_base)
        else:
            query, query_pre = self._get_query_with_pre(x, y_base)
            source_delta, source_details = self._source_retrieval(
                query, y_base=y_base
            )
            online_delta_raw, online_similarity = self._online_delta_raw(query)
            (
                online_delta,
                online_gate,
                online_similarity_factor,
                online_norm_factor,
            ) = self.apply_online_gate(
                y_base,
                source_delta,
                online_delta_raw,
                online_similarity,
            )
            frequency_delta = torch.zeros_like(source_delta)
        routing_labels, routing_similarity, routing_used = (
            self._utility_route_details(query)
        )
        if (
            self.unified_retrieval_enabled
            and self.bank_mode == "source_online"
        ):
            bank_keys, bank_values = self.make_bank()
            bank_delta, online_similarity = (
                self.retrieve_from_query_with_similarity(
                    query,
                    bank_keys=bank_keys,
                    bank_values=bank_values,
                )
            )
            # Report the online contribution as the joint-bank prediction
            # minus the frozen source-only counterfactual.  The actual output
            # uses one softmax over all source and online slots.
            online_delta = bank_delta - source_delta
            online_delta_raw = online_delta
            online_gate = torch.ones_like(online_similarity)
            online_similarity_factor = torch.ones_like(online_similarity)
            online_norm_factor = torch.ones_like(online_similarity)
        else:
            bank_delta = source_delta + online_delta
        y_final = y_base + bank_delta + frequency_delta
        return y_final, {
            "query": query,
            "query_pre": query_pre,
            "bank_delta": bank_delta,
            "source_delta": source_delta,
            **source_details,
            "online_delta": online_delta,
            "online_delta_raw": online_delta_raw,
            "online_similarity": online_similarity,
            "online_gate": online_gate,
            "online_similarity_factor": online_similarity_factor,
            "online_norm_factor": online_norm_factor,
            "online_routing_labels": routing_labels,
            "online_routing_similarity": routing_similarity,
            "online_routing_used": routing_used,
            "frequency_delta": frequency_delta,
        }

    def forward(self, y_base: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_details(y_base, x)[0]

    @torch.no_grad()
    def commit_candidate(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        sample_id: int,
        replace_slot: Optional[int] = None,
    ) -> int:
        if replace_slot is None:
            free_slots = torch.nonzero(~self.online_valid, as_tuple=False).flatten()
            if free_slots.numel() == 0:
                raise RuntimeError("No free online prototype slot is available.")
            slot = int(free_slots[0].item())
        else:
            slot = int(replace_slot)
            if slot < 0 or slot >= self.n_online:
                raise IndexError(f"Invalid online prototype slot: {slot}")
        self.online_keys[:, slot].copy_(
            F.normalize(key.to(self.online_keys.device), p=2, dim=-1)
        )
        self.online_values[:, slot].copy_(value.to(self.online_values.device))
        self.online_valid[slot] = True
        self.online_sample_ids[slot] = int(sample_id)
        return slot


class TPAOnlineMemory:
    """Distill candidates and admit them only when replay MSE improves."""

    VALID_DISTILL_MODES = {
        "mean",
        "query_weighted",
        "optimized",
        "optimized_mean",
        "optimized_sample",
        "legacy_mean",
        "legacy_optimized_mean",
        "legacy_separate_mean",
        "legacy_label_mean",
        # Output-space distillation variants used by the current ablation.
        "distill_only",
        "distill_rebase",
    }
    OPTIMIZED_DISTILL_MODES = {
        "legacy_optimized_mean",
        "optimized",
        "optimized_mean",
        "optimized_sample",
    }
    VALID_LEGACY_VALUE_MODES = {
        "final_minus_base",
        "final_minus_base_source",
        "gt_minus_base_source",
    }

    def __init__(
        self,
        adapter: TPAPrototypeAdapter,
        anchor_capacity: int = 64,
        distill_mode: str = "mean",
        legacy_value_mode: str = "final_minus_base",
        replay_batch_size: int = 128,
        coherence_eps: float = 1e-8,
        replacement_enabled: bool = True,
        delayed_admission_enabled: bool = False,
        prototype_opt_steps: int = 10,
        prototype_opt_lr: float = 1e-2,
        historical_replay_only: bool = False,
        diverse_replay_only: bool = False,
        stop_when_full: bool = False,
        online_update_strategy: str = "legacy",
        online_warmup_batches: int = 16,
        online_max_replacements: int = -1,
        online_value_update_alpha: float = 1.0,
        online_replace_key: bool = False,
        online_value_training: str = "none",
    ):
        if distill_mode not in self.VALID_DISTILL_MODES:
            raise ValueError(
                f"Unknown distillation mode {distill_mode!r}; expected one of "
                f"{sorted(self.VALID_DISTILL_MODES)}."
            )
        self.adapter = adapter
        self.anchors = DiverseOnlineAnchorBuffer(anchor_capacity)
        if legacy_value_mode not in self.VALID_LEGACY_VALUE_MODES:
            raise ValueError(
                f"Unknown legacy value mode {legacy_value_mode!r}; expected one of "
                f"{sorted(self.VALID_LEGACY_VALUE_MODES)}."
            )
        self.distill_mode = distill_mode
        self.legacy_value_mode = legacy_value_mode
        self.replay_batch_size = int(replay_batch_size)
        self.coherence_eps = float(coherence_eps)
        self.replacement_enabled = bool(replacement_enabled)
        self.delayed_admission_enabled = bool(delayed_admission_enabled)
        self.prototype_opt_steps = int(prototype_opt_steps)
        self.prototype_opt_lr = float(prototype_opt_lr)
        self.historical_replay_only = bool(historical_replay_only)
        self.diverse_replay_only = bool(diverse_replay_only)
        self.stop_when_full = bool(stop_when_full)
        valid_update_strategies = {
            "legacy",
            "stop_when_full",
            "warmup_then_stop",
            "warmup_then_replace",
            "fifo_replace",
            "most_similar_replace",
        }
        if online_update_strategy not in valid_update_strategies:
            raise ValueError(
                f"Unknown online update strategy {online_update_strategy!r}; "
                f"expected one of {sorted(valid_update_strategies)}."
            )
        self.online_update_strategy = str(online_update_strategy)
        self.online_warmup_batches = int(online_warmup_batches)
        if self.online_warmup_batches < 0:
            raise ValueError("Online warmup batches cannot be negative.")
        self.warmup_batches_seen = 0
        self.replacement_count = 0
        self.online_max_replacements = int(online_max_replacements)
        if self.online_max_replacements < -1:
            raise ValueError(
                "Maximum online replacements must be -1 (unlimited) or non-negative."
            )
        self.online_value_update_alpha = float(online_value_update_alpha)
        if not 0.0 <= self.online_value_update_alpha <= 1.0:
            raise ValueError("Online value update alpha must be in [0, 1].")
        self.online_replace_key = bool(online_replace_key)
        valid_value_training = {
            "none",
            "recent_only",
            "recent_replay",
            "joint_kv",
        }
        if online_value_training not in valid_value_training:
            raise ValueError(
                f"Unknown online value training {online_value_training!r}; expected one of {sorted(valid_value_training)}."
            )
        self.online_value_training = str(online_value_training)
        # Number of accepted replacement events whose value was actually
        # changed.  Alpha=0 intentionally produces no effective value update.
        self.value_update_count = 0
        # Only the first accepted replacement is traced. The replay set stays
        # fixed while the frequency adapter receives updates 0/1/4/8.
        self._pending_first_replacement_trace: Optional[Dict] = None
        self._active_first_replacement_trace: Optional[Dict] = None
        if self.historical_replay_only and self.diverse_replay_only:
            raise ValueError(
                "Historical-only and diverse-only replay are mutually exclusive."
            )
        if self.prototype_opt_steps < 0:
            raise ValueError("Prototype optimization steps cannot be negative.")
        if self.prototype_opt_lr <= 0:
            raise ValueError("Prototype optimization LR must be positive.")
        if (
            self.distill_mode
            in {"legacy_mean", "legacy_optimized_mean", "legacy_label_mean"}
            and not self.adapter.unified_retrieval_enabled
        ):
            raise ValueError(
                "Legacy mean candidates require unified retrieval."
            )
        if self.distill_mode == "legacy_separate_mean" and (
            self.adapter.unified_retrieval_enabled
        ):
            raise ValueError(
                "Legacy separate mean candidates require separate retrieval."
            )
        if self.distill_mode == "optimized" and not (
            self.adapter.unified_retrieval_enabled
        ):
            raise ValueError(
                "Legacy optimized candidates require unified retrieval."
            )
        if self.distill_mode in {"optimized_mean", "optimized_sample"} and (
            self.adapter.unified_retrieval_enabled
        ):
            raise ValueError(
                "Separate optimized candidates require separate retrieval."
            )
        if (
            self.distill_mode in self.OPTIMIZED_DISTILL_MODES
            and self.delayed_admission_enabled
        ):
            raise ValueError(
                "Optimized candidates use immediate replay admission; "
                "delayed admission must be disabled."
            )
        self.utility_routing_enabled = bool(adapter.utility_routing_enabled)
        self.utility_router = adapter.utility_router
        self.next_sample_id = 0
        self.update_history: List[Dict] = []
        self.pending_candidate: Optional[Dict] = None
        self.last_distill_metadata: Dict = {}
        # The runner supplies this callback for output distillation and for
        # fixed-capacity value training. It trains/evaluates a shadow
        # frequency adapter and returns whether the complete state commits.
        self.rebase_callback = None

    def _prediction_from_online_bank(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        source_delta: torch.Tensor,
        online_keys: torch.Tensor,
        online_values: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        detach_online_gate: bool = False,
    ) -> torch.Tensor:
        """Evaluate a trial online bank with the configured retrieval semantics."""

        if self.adapter.unified_retrieval_enabled:
            bank_keys = torch.cat(
                [F.normalize(self.adapter.static_keys, p=2, dim=-1), online_keys], dim=1
            )
            bank_values = torch.cat(
                [self.adapter.static_values, online_values], dim=1
            )
            bank_delta = self.adapter.retrieve_from_query(
                query, bank_keys=bank_keys, bank_values=bank_values
            )
            prediction = y_base + bank_delta
            return (
                prediction
                if frequency_delta is None
                else prediction + frequency_delta
            )

        online_delta_raw, online_similarity = (
            self.adapter.retrieve_from_query_with_similarity(
                query,
                bank_keys=online_keys,
                bank_values=online_values,
            )
        )
        if detach_online_gate:
            # Preserve the current gate value while preventing the norm factor
            # from producing a singular gradient at zero correction. Gate
            # parameters and retrieval semantics themselves are unchanged.
            with torch.no_grad():
                _, online_gate, _, _ = self.adapter.apply_online_gate(
                    y_base,
                    source_delta,
                    online_delta_raw.detach(),
                    online_similarity.detach(),
                )
            online_delta = online_delta_raw * online_gate.unsqueeze(1)
        else:
            online_delta, _, _, _ = self.adapter.apply_online_gate(
                y_base,
                source_delta,
                online_delta_raw,
                online_similarity,
            )
        prediction = y_base + source_delta + online_delta
        return (
            prediction
            if frequency_delta is None
            else prediction + frequency_delta
        )

    def _candidate_training_loss(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        candidate_key: torch.Tensor,
        candidate_value: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        target_prediction: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        online_keys, online_values, _ = self.adapter.make_online_bank(
            candidate_key=F.normalize(candidate_key, p=2, dim=-1),
            candidate_value=candidate_value,
        )
        prediction = self._prediction_from_online_bank(
            query,
            y_base,
            source_delta,
            online_keys,
            online_values,
            frequency_delta=frequency_delta,
        )
        target = y_gt if target_prediction is None else target_prediction
        return F.mse_loss(prediction, target)

    @torch.no_grad()
    def _minimum_batch_mse_initialization(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
        """Choose the observed q/residual pair with minimum full-batch MSE."""

        query = F.normalize(query, p=2, dim=-1)
        candidate_values = residual.permute(0, 2, 1)
        bank_keys, bank_values = self.adapter.make_bank()
        base_similarity = torch.einsum("bvd,vnd->bvn", query, bank_keys)
        best_index = -1
        best_loss = float("inf")
        chunk_size = 8
        for start in range(0, query.shape[0], chunk_size):
            stop = min(start + chunk_size, query.shape[0])
            candidate_keys = query[start:stop]
            values = candidate_values[start:stop]
            candidate_similarity = torch.einsum(
                "bvd,cvd->cbv", query, candidate_keys
            )
            logits = torch.cat(
                [
                    base_similarity.unsqueeze(0).expand(
                        stop - start, -1, -1, -1
                    ),
                    candidate_similarity.unsqueeze(-1),
                ],
                dim=-1,
            )
            weights = F.softmax(
                self.adapter.temperature * logits, dim=-1
            )
            correction = torch.einsum(
                "cbvn,vnh->cbvh", weights[..., :-1], bank_values
            )
            correction = correction + (
                weights[..., -1:].mul(values[:, None, :, :])
            )
            prediction = y_base.unsqueeze(0) + correction.permute(0, 1, 3, 2)
            losses = (prediction - y_gt.unsqueeze(0)).square().mean(
                dim=(1, 2, 3)
            )
            local_index = int(torch.argmin(losses).item())
            local_loss = float(losses[local_index].item())
            if local_loss < best_loss:
                best_loss = local_loss
                best_index = start + local_index
        return (
            query[best_index].clone(),
            candidate_values[best_index].clone(),
            best_index,
            best_loss,
        )

    def _optimize_candidate(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        candidate_key: torch.Tensor,
        candidate_value: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        target_prediction: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Optimize only one temporary key/value pair on recent labels."""

        key_parameter = torch.nn.Parameter(candidate_key.detach().clone())
        value_parameter = torch.nn.Parameter(candidate_value.detach().clone())
        optimizer = torch.optim.Adam(
            [key_parameter, value_parameter], lr=self.prototype_opt_lr
        )
        with torch.enable_grad():
            initial_loss = float(
                self._candidate_training_loss(
                    query,
                    y_base,
                    y_gt,
                    source_delta,
                    key_parameter,
                    value_parameter,
                    frequency_delta=frequency_delta,
                    target_prediction=target_prediction,
                ).detach().item()
            )
            for _ in range(self.prototype_opt_steps):
                optimizer.zero_grad(set_to_none=True)
                loss = self._candidate_training_loss(
                    query,
                    y_base,
                    y_gt,
                    source_delta,
                    key_parameter,
                    value_parameter,
                    frequency_delta=frequency_delta,
                    target_prediction=target_prediction,
                )
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    key_parameter.copy_(
                        F.normalize(key_parameter, p=2, dim=-1)
                    )
            final_loss = float(
                self._candidate_training_loss(
                    query,
                    y_base,
                    y_gt,
                    source_delta,
                    key_parameter,
                    value_parameter,
                    frequency_delta=frequency_delta,
                    target_prediction=target_prediction,
                ).detach().item()
            )
        return (
            F.normalize(key_parameter.detach(), p=2, dim=-1),
            value_parameter.detach(),
            initial_loss,
            final_loss,
        )

    @torch.no_grad()
    def distill_candidate(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        candidate_delta: Optional[torch.Tensor] = None,
        teacher_prediction: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Create a mean, query-weighted, or task-optimized candidate."""

        query = query.detach()
        gt_source_residual = (y_gt - y_base - source_delta).detach()
        model_source_residual = None
        if self.distill_mode in {
            "legacy_mean",
            "legacy_optimized_mean",
            "legacy_separate_mean",
        }:
            if candidate_delta is None:
                raise ValueError(
                    "Legacy mean requires the current Y_final-Y_base delta."
                )
            final_minus_base = candidate_delta.detach()
            model_source_residual = final_minus_base - source_delta.detach()
            if self.distill_mode == "legacy_separate_mean":
                if self.legacy_value_mode == "final_minus_base":
                    delta = final_minus_base
                elif self.legacy_value_mode == "final_minus_base_source":
                    delta = model_source_residual
                else:
                    delta = gt_source_residual
            else:
                delta = final_minus_base
        elif self.distill_mode in {"distill_only", "distill_rebase"}:
            # Keep the current model-generated source-relative residual only
            # as initialization.  The optimization target below is the full
            # current prediction (the stop-gradient teacher), not GT residual.
            if candidate_delta is None:
                raise ValueError(
                    "Output-space distillation requires Y_final-Y_base."
                )
            delta = (candidate_delta.detach() - source_delta.detach())
        elif self.adapter.unified_retrieval_enabled:
            delta = (y_gt - y_base).detach()
        else:
            # Separate retrieval stores only the residual left unexplained by
            # the frozen source prototype bank.
            delta = gt_source_residual

        if self.distill_mode in {"distill_only", "distill_rebase"} and teacher_prediction is None:
            current_keys, current_values, _ = self.adapter.make_online_bank()
            teacher_prediction = self._prediction_from_online_bank(
                query, y_base, source_delta, current_keys, current_values,
                frequency_delta=frequency_delta,
            ).detach()

        target_flat = delta.float().reshape(delta.shape[0], -1)
        value_diagnostics = {
            "legacy_value_mode": self.legacy_value_mode,
            "distill_target_mean_abs": float(delta.abs().mean().item()),
            "distill_target_std": float(delta.float().std(unbiased=False).item()),
            "distill_target_mean_l2": float(
                target_flat.norm(dim=1).mean().item()
            ),
            "distill_target_rms": float(
                target_flat.square().mean().sqrt().item()
            ),
        }
        if model_source_residual is not None:
            model_flat = model_source_residual.float().reshape(
                model_source_residual.shape[0], -1
            )
            gt_flat = gt_source_residual.float().reshape(
                gt_source_residual.shape[0], -1
            )
            value_diagnostics["model_gt_residual_cosine"] = float(
                F.cosine_similarity(
                    model_flat, gt_flat, dim=1, eps=self.coherence_eps
                ).mean().item()
            )
            model_centered = model_flat - model_flat.mean(dim=1, keepdim=True)
            gt_centered = gt_flat - gt_flat.mean(dim=1, keepdim=True)
            value_diagnostics["model_gt_residual_correlation"] = float(
                F.cosine_similarity(
                    model_centered,
                    gt_centered,
                    dim=1,
                    eps=self.coherence_eps,
                ).mean().item()
            )
        self.last_distill_metadata = {}

        if self.distill_mode in {"distill_only", "distill_rebase"}:
            candidate_key = F.normalize(query.mean(dim=0), p=2, dim=-1)
            candidate_value = delta.mean(dim=0).permute(1, 0)
            initializer = "mean_query_mean_model_source_residual"
            initialization_metadata = {}
        elif self.distill_mode == "optimized":
            (
                candidate_key,
                candidate_value,
                sample_index,
                selection_mse,
            ) = self._minimum_batch_mse_initialization(
                query, y_base, y_gt, delta
            )
            initializer = "minimum_candidate_batch_mse"
            initialization_metadata = {
                "initial_sample_index": sample_index,
                "selection_batch_mse": selection_mse,
            }
        elif self.distill_mode == "legacy_optimized_mean":
            candidate_key = F.normalize(query.mean(dim=0), p=2, dim=-1)
            candidate_value = delta.mean(dim=0).permute(1, 0)
            initializer = "mean_query_mean_current_model_delta_optimized"
            initialization_metadata = {}
        elif self.distill_mode == "optimized_mean":
            candidate_key = F.normalize(query.mean(dim=0), p=2, dim=-1)
            candidate_value = delta.mean(dim=0).permute(1, 0)
            initializer = "mean_query_mean_source_residual"
            initialization_metadata = {}
        elif self.distill_mode == "optimized_sample":
            current_keys, current_values, _ = self.adapter.make_online_bank()
            current_prediction = self._prediction_from_online_bank(
                query,
                y_base,
                source_delta,
                current_keys,
                current_values,
                frequency_delta=frequency_delta,
            )
            sample_losses = (current_prediction - y_gt).square().mean(
                dim=(1, 2)
            )
            sample_index = int(torch.argmax(sample_losses).item())
            candidate_key = F.normalize(
                query[sample_index].clone(), p=2, dim=-1
            )
            candidate_value = delta[sample_index].permute(1, 0).clone()
            initializer = "maximum_current_prediction_mse_sample"
            initialization_metadata = {
                "initial_sample_index": sample_index,
                "initial_sample_prediction_mse": float(
                    sample_losses[sample_index].item()
                ),
            }
        else:
            candidate_key = F.normalize(query.mean(dim=0), p=2, dim=-1)
            if self.distill_mode in {
                "mean",
                "legacy_mean",
                "legacy_separate_mean",
                "legacy_label_mean",
            }:
                candidate_value = delta.mean(dim=0).permute(1, 0)
                if self.distill_mode == "legacy_separate_mean":
                    initializer = f"mean_query_mean_{self.legacy_value_mode}"
                elif self.distill_mode == "legacy_mean":
                    initializer = "mean_query_mean_current_model_delta"
                elif self.distill_mode == "legacy_label_mean":
                    initializer = "mean_query_mean_ground_truth_base_delta"
                else:
                    initializer = "mean_query_mean_source_residual"
            else:
                similarity = torch.einsum("mvd,vd->mv", query, candidate_key)
                sample_weights = F.softmax(
                    self.adapter.temperature * similarity, dim=0
                )
                candidate_value = torch.einsum(
                    "mv,mhv->vh", sample_weights, delta
                )
                initializer = "mean_query_query_weighted_source_residual"
            initialization_metadata = {}

        if self.distill_mode in self.OPTIMIZED_DISTILL_MODES or self.distill_mode in {"distill_only", "distill_rebase"}:
            (
                candidate_key,
                candidate_value,
                initial_loss,
                final_loss,
            ) = self._optimize_candidate(
                query,
                y_base,
                y_gt,
                source_delta,
                candidate_key,
                candidate_value,
                frequency_delta=(
                    None
                    if self.distill_mode in {"distill_only", "distill_rebase"}
                    else frequency_delta
                ),
                target_prediction=(
                    teacher_prediction
                    if self.distill_mode in {"distill_only", "distill_rebase"}
                    else None
                ),
            )
        else:
            initial_loss = float(
                self._candidate_training_loss(
                    query,
                    y_base,
                    y_gt,
                    source_delta,
                    candidate_key,
                    candidate_value,
                    frequency_delta=frequency_delta,
                ).item()
            )
            final_loss = initial_loss

        self.last_distill_metadata = {
            "initializer": initializer,
            **value_diagnostics,
            **initialization_metadata,
            "optimization_initial_mse": initial_loss,
            "optimization_final_mse": final_loss,
            "recent_mse_before": initial_loss,
            "recent_mse_after": final_loss,
            "prototype_opt_steps": (
                self.prototype_opt_steps
                if self.distill_mode in self.OPTIMIZED_DISTILL_MODES or self.distill_mode in {"distill_only", "distill_rebase"}
                else 0
            ),
            "prototype_opt_lr": (
                self.prototype_opt_lr
                if self.distill_mode in self.OPTIMIZED_DISTILL_MODES or self.distill_mode in {"distill_only", "distill_rebase"}
                else 0.0
            ),
            "candidate_value_rms": float(
                candidate_value.square().mean().sqrt().item()
            ),
            "candidate_value_mean_abs": float(
                candidate_value.abs().mean().item()
            ),
            "candidate_value_std": float(
                candidate_value.float().std(unbiased=False).item()
            ),
            "candidate_value_mean_channel_l2": float(
                candidate_value.float().norm(dim=-1).mean().item()
            ),
        }
        numerator = candidate_value.pow(2).sum()
        denominator = delta.pow(2).sum(dim=(1, 2)).mean()
        coherence = float(
            (numerator / denominator.clamp_min(self.coherence_eps)).item()
        )
        return candidate_key, candidate_value, coherence

    def _make_recent_records(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        enc_history: Optional[torch.Tensor] = None,
    ) -> List[AnchorRecord]:
        records = []
        for batch_index in range(query.shape[0]):
            sample_id = self.next_sample_id
            self.next_sample_id += 1
            base_error = float(
                F.mse_loss(y_base[batch_index], y_gt[batch_index]).item()
            )
            records.append(
                AnchorRecord(
                    sample_id=sample_id,
                    query=query[batch_index].detach().float().cpu(),
                    y_base=y_base[batch_index].detach().float().cpu(),
                    y_gt=y_gt[batch_index].detach().float().cpu(),
                    source_delta=source_delta[batch_index]
                    .detach()
                    .float()
                    .cpu(),
                    base_error=base_error,
                    frequency_delta=(
                        frequency_delta[batch_index]
                        if frequency_delta is not None
                        else torch.zeros_like(y_base[batch_index])
                    ).detach().float().cpu(),
                    enc_history=(
                        enc_history[batch_index].detach().float().cpu()
                        if enc_history is not None
                        else None
                    ),
                )
            )
        return records

    @staticmethod
    def _deduplicate(
        recent: Sequence[AnchorRecord], anchors: Iterable[AnchorRecord]
    ) -> List[AnchorRecord]:
        replay = list(recent)
        seen = {record.sample_id for record in recent}
        replay.extend(record for record in anchors if record.sample_id not in seen)
        return replay

    def _diverse_replay_with_recent(
        self, recent: Sequence[AnchorRecord]
    ) -> List[AnchorRecord]:
        """Select one capacity-limited diverse replay after adding recent."""

        selector = DiverseOnlineAnchorBuffer(self.anchors.capacity)
        selector.records = list(self.anchors.records)
        for record in recent:
            selector.add(record)
        return list(selector.records)

    @torch.no_grad()
    def _replay_loss(
        self,
        records: Sequence[AnchorRecord],
        bank_keys: torch.Tensor,
        bank_values: torch.Tensor,
    ) -> float:
        if not records:
            return float("inf")
        device = self.adapter.static_keys.device
        squared_error = 0.0
        element_count = 0
        for start in range(0, len(records), self.replay_batch_size):
            batch = records[start : start + self.replay_batch_size]
            query = torch.stack([record.query for record in batch]).to(device)
            y_base = torch.stack([record.y_base for record in batch]).to(device)
            y_gt = torch.stack([record.y_gt for record in batch]).to(device)
            source_delta = torch.stack(
                [record.source_delta for record in batch]
            ).to(device)
            frequency_delta = torch.stack(
                [
                    record.frequency_delta
                    if record.frequency_delta is not None
                    else torch.zeros_like(record.y_base)
                    for record in batch
                ]
            ).to(device)
            prediction = self._prediction_from_online_bank(
                query,
                y_base,
                source_delta,
                bank_keys,
                bank_values,
                frequency_delta=frequency_delta,
            )
            squared_error += float(
                F.mse_loss(prediction, y_gt, reduction="sum").item()
            )
            element_count += y_gt.numel()
        return squared_error / element_count

    @torch.no_grad()
    def _replay_loss_with_adapter(
        self,
        records: Sequence[AnchorRecord],
        adapter: TPAPrototypeAdapter,
    ) -> float:
        """Replay MSE using a temporary adapter and recomputed frequency output.

        Rebase must evaluate the shadow frequency parameters, rather than the
        cached frequency deltas recorded before the rebase.  New anchors keep
        their encoder history for this purpose; old checkpoints gracefully
        fall back to the cached delta.
        """

        if not records:
            return float("inf")
        device = adapter.static_keys.device
        online_keys, online_values, _ = adapter.make_online_bank()
        squared_error = 0.0
        element_count = 0
        for start in range(0, len(records), self.replay_batch_size):
            batch = records[start : start + self.replay_batch_size]
            query = torch.stack([record.query for record in batch]).to(device)
            y_base = torch.stack([record.y_base for record in batch]).to(device)
            y_gt = torch.stack([record.y_gt for record in batch]).to(device)
            source_delta = torch.stack(
                [record.source_delta for record in batch]
            ).to(device)
            if all(record.enc_history is not None for record in batch):
                enc_history = torch.stack(
                    [record.enc_history for record in batch]
                ).to(device)
                frequency_delta = adapter._frequency_delta(enc_history, y_base)
            else:
                frequency_delta = torch.stack(
                    [
                        record.frequency_delta
                        if record.frequency_delta is not None
                        else torch.zeros_like(record.y_base)
                        for record in batch
                    ]
                ).to(device)
            online_delta_raw, online_similarity = (
                adapter.retrieve_from_query_with_similarity(
                    query, bank_keys=online_keys, bank_values=online_values
                )
            )
            online_delta, _, _, _ = adapter.apply_online_gate(
                y_base, source_delta, online_delta_raw, online_similarity
            )
            prediction = y_base + source_delta + online_delta + frequency_delta
            squared_error += float(
                F.mse_loss(prediction, y_gt, reduction="sum").item()
            )
            element_count += y_gt.numel()
        return squared_error / element_count

    def _equal_replay_records(
        self, recent: Sequence[AnchorRecord]
    ) -> List[AnchorRecord]:
        """Return a deterministic, size-matched sample from diverse anchors."""

        if not recent or not self.anchors.records:
            return []
        recent_ids = {record.sample_id for record in recent}
        historical = [
            record
            for record in self.anchors.records
            if record.sample_id not in recent_ids
        ]
        if not historical:
            return []
        count = min(len(recent), len(historical))
        if len(historical) == count:
            return historical
        # Evenly cover the already diverse buffer instead of introducing a
        # stochastic replay sampler or another weighting hyperparameter.
        indices = torch.linspace(
            0, len(historical) - 1, count, dtype=torch.float32
        ).round().long().tolist()
        return [historical[index] for index in indices]

    def _value_training_loss(
        self,
        records: Sequence[AnchorRecord],
        online_values: torch.Tensor,
    ) -> torch.Tensor:
        """Full prediction MSE for a trial set of online values.

        The current frequency branch is treated as fixed. When encoder
        histories are available, its output is recomputed and detached so the
        value optimizer still sees the complete prediction chain without
        updating frequency parameters.
        """

        if not records:
            return online_values.sum() * 0.0
        device = self.adapter.static_keys.device
        online_keys, _, _ = self.adapter.make_online_bank()
        total_squared_error = online_values.new_zeros(())
        total_count = 0
        for start in range(0, len(records), self.replay_batch_size):
            batch = records[start : start + self.replay_batch_size]
            query = torch.stack([record.query for record in batch]).to(device)
            y_base = torch.stack([record.y_base for record in batch]).to(device)
            y_gt = torch.stack([record.y_gt for record in batch]).to(device)
            source_delta = torch.stack(
                [record.source_delta for record in batch]
            ).to(device)
            if all(record.enc_history is not None for record in batch):
                enc_history = torch.stack(
                    [record.enc_history for record in batch]
                ).to(device)
                with torch.no_grad():
                    frequency_delta = self.adapter._frequency_delta(
                        enc_history, y_base
                    )
            else:
                frequency_delta = torch.stack(
                    [
                        record.frequency_delta
                        if record.frequency_delta is not None
                        else torch.zeros_like(record.y_base)
                        for record in batch
                    ]
                ).to(device)
            prediction = self._prediction_from_online_bank(
                query,
                y_base,
                source_delta,
                online_keys.detach(),
                online_values,
                frequency_delta=frequency_delta.detach(),
                detach_online_gate=True,
            )
            total_squared_error = total_squared_error + (
                prediction - y_gt
            ).square().sum()
            total_count += y_gt.numel()
        return total_squared_error / max(1, total_count)

    def _joint_memory_training_loss(
        self,
        records: Sequence[AnchorRecord],
        online_keys: torch.Tensor,
        online_values: torch.Tensor,
    ) -> torch.Tensor:
        """Full prediction MSE for a trial joint key/value bank.

        Keys are normalized on the retrieval path so the trial parameters have
        the same cosine-softmax semantics as the persistent online bank.  The
        gate value is kept fixed during the trial, matching the existing
        value-only optimization objective while allowing all soft-retrieval
        keys to receive gradients.
        """

        if not records:
            return online_values.sum() * 0.0 + online_keys.sum() * 0.0
        device = self.adapter.static_keys.device
        total_squared_error = online_values.new_zeros(())
        total_count = 0
        normalized_keys = F.normalize(online_keys, p=2, dim=-1)
        for start in range(0, len(records), self.replay_batch_size):
            batch = records[start : start + self.replay_batch_size]
            query = torch.stack([record.query for record in batch]).to(device)
            y_base = torch.stack([record.y_base for record in batch]).to(device)
            y_gt = torch.stack([record.y_gt for record in batch]).to(device)
            source_delta = torch.stack(
                [record.source_delta for record in batch]
            ).to(device)
            if all(record.enc_history is not None for record in batch):
                enc_history = torch.stack(
                    [record.enc_history for record in batch]
                ).to(device)
                with torch.no_grad():
                    frequency_delta = self.adapter._frequency_delta(
                        enc_history, y_base
                    )
            else:
                frequency_delta = torch.stack(
                    [
                        record.frequency_delta
                        if record.frequency_delta is not None
                        else torch.zeros_like(record.y_base)
                        for record in batch
                    ]
                ).to(device)
            prediction = self._prediction_from_online_bank(
                query,
                y_base,
                source_delta,
                normalized_keys,
                online_values,
                frequency_delta=frequency_delta.detach(),
                detach_online_gate=True,
            )
            total_squared_error = total_squared_error + (
                prediction - y_gt
            ).square().sum()
            total_count += y_gt.numel()
        return total_squared_error / max(1, total_count)

    @staticmethod
    def _key_cosine_stats(keys: torch.Tensor) -> Dict[str, float]:
        """Return compact within-bank key cosine diagnostics."""

        if keys.shape[1] < 2:
            return {
                "pairwise_mean": float("nan"),
                "pairwise_min": float("nan"),
                "pairwise_max": float("nan"),
            }
        normalized = F.normalize(keys.float(), p=2, dim=-1)
        pairwise = torch.einsum("vnd,vmd->vnm", normalized, normalized).mean(0)
        mask = ~torch.eye(
            pairwise.shape[0], dtype=torch.bool, device=pairwise.device
        )
        values = pairwise[mask]
        return {
            "pairwise_mean": float(values.mean().item()),
            "pairwise_min": float(values.min().item()),
            "pairwise_max": float(values.max().item()),
        }

    @staticmethod
    def _key_drift_stats(
        old_keys: torch.Tensor, new_keys: torch.Tensor
    ) -> Dict[str, float]:
        """Return cosine drift between corresponding old and new keys."""

        old_normalized = F.normalize(old_keys.float(), p=2, dim=-1)
        new_normalized = F.normalize(new_keys.float(), p=2, dim=-1)
        cosine = (old_normalized * new_normalized).sum(dim=-1).flatten()
        return {
            "key_drift_mean_cosine": float(cosine.mean().item()),
            "key_drift_min_cosine": float(cosine.min().item()),
            "key_drift_max_cosine": float(cosine.max().item()),
        }

    def _value_memory_metrics(
        self,
        recent: Sequence[AnchorRecord],
        replay: Sequence[AnchorRecord],
        online_values: torch.Tensor,
    ) -> Dict[str, float]:
        """Evaluate recent/replay MSE and value norm for logging."""

        with torch.no_grad():
            recent_loss = float(
                self._value_training_loss(recent, online_values).item()
            )
            replay_loss = float(
                self._value_training_loss(replay, online_values).item()
            ) if replay else float("inf")
        return {
            "recent_mse": recent_loss,
            "replay_mse": replay_loss,
            "value_norm": float(online_values.float().norm().item()),
            "value_rms": float(online_values.float().square().mean().sqrt().item()),
        }

    def _online_memory_metrics(
        self,
        recent: Sequence[AnchorRecord],
        replay: Sequence[AnchorRecord],
        online_keys: torch.Tensor,
        online_values: torch.Tensor,
    ) -> Dict[str, float]:
        """Evaluate trial key/value banks on recent and replay records."""

        with torch.no_grad():
            recent_loss = float(
                self._joint_memory_training_loss(
                    recent, online_keys, online_values
                ).item()
            )
            replay_loss = (
                float(
                    self._joint_memory_training_loss(
                        replay, online_keys, online_values
                    ).item()
                )
                if replay
                else float("inf")
            )
        return {
            "recent_mse": recent_loss,
            "replay_mse": replay_loss,
            "value_norm": float(online_values.float().norm().item()),
            "value_rms": float(online_values.float().square().mean().sqrt().item()),
        }

    def optimize_online_values(
        self,
        recent: Sequence[AnchorRecord],
        replay: Sequence[AnchorRecord],
        validation_replay: Sequence[AnchorRecord],
        rebase_callback=None,
    ) -> Dict:
        """Optimize fixed online keys' values, then optionally rebase adapter.

        ``recent_only`` uses only recent labels as its optimization objective;
        ``recent_replay`` uses an equal-sized recent/replay mixture. The
        complete updated memory plus shadow adapter is accepted only when its
        validation replay MSE improves the current system.
        """

        if self.online_value_training == "joint_kv":
            return self.optimize_online_keys_values(
                recent=recent,
                replay=replay,
                validation_replay=validation_replay,
                rebase_callback=rebase_callback,
            )

        old_values = self.adapter.online_values.detach().clone()
        before = self._value_memory_metrics(recent, replay, old_values)
        if self.online_value_training == "recent_replay" and replay:
            objective_before = 0.5 * before["recent_mse"] + 0.5 * before["replay_mse"]
        else:
            objective_before = before["recent_mse"]

        trial_values = torch.nn.Parameter(old_values.clone())
        optimizer = torch.optim.Adam(
            [trial_values], lr=self.prototype_opt_lr
        )
        with torch.enable_grad():
            for _ in range(max(1, self.prototype_opt_steps)):
                optimizer.zero_grad(set_to_none=True)
                recent_loss = self._value_training_loss(recent, trial_values)
                if self.online_value_training == "recent_replay" and replay:
                    replay_loss = self._value_training_loss(replay, trial_values)
                    objective = 0.5 * recent_loss + 0.5 * replay_loss
                else:
                    objective = recent_loss
                objective.backward()
                optimizer.step()
        after = self._value_memory_metrics(recent, replay, trial_values.detach())
        if self.online_value_training == "recent_replay" and replay:
            objective_after = 0.5 * after["recent_mse"] + 0.5 * after["replay_mse"]
        else:
            objective_after = after["recent_mse"]

        validation_old = self._replay_loss_with_adapter(
            validation_replay, self.adapter
        )
        rebase_result = {}
        accepted = False
        if rebase_callback is not None:
            rebase_result = dict(
                rebase_callback(
                    updated_values=trial_values.detach(),
                    replay=validation_replay,
                    recent_records=recent,
                    baseline_loss=validation_old,
                )
                or {}
            )
            accepted = bool(rebase_result.get("accepted", False))
        else:
            validation_new = self._replay_loss_with_values(
                validation_replay, trial_values.detach()
            )
            accepted = bool(validation_new < validation_old)
            rebase_result = {
                "rebase_attempted": False,
                "replay_old_mse": validation_old,
                "replay_new_mse": validation_new,
            }

        if accepted:
            with torch.no_grad():
                self.adapter.online_values.copy_(trial_values.detach())
            self.value_update_count += 1

        result = {
            "candidate_id": int(recent[-1].sample_id) if recent else -1,
            "distill_mode": self.distill_mode,
            "distill_coherence": 0.0,
            "baseline_replay_mse": validation_old,
            "candidate_replay_mse": float(rebase_result.get("replay_new_mse", validation_old)),
            "best_replay_mse": float(rebase_result.get("replay_new_mse", validation_old)),
            "online_value_training": self.online_value_training,
            "online_value_update_attempted": True,
            "online_value_update_accepted": accepted,
            "accepted": accepted,
            "value_update_count": self.value_update_count,
            "online_count": self.adapter.online_count,
            "recent_mse_before": before["recent_mse"],
            "recent_mse_after": after["recent_mse"],
            "replay_mse_before": before["replay_mse"],
            "replay_mse_after": after["replay_mse"],
            "memory_objective_before": objective_before,
            "memory_objective_after": objective_after,
            "replay_old_mse": validation_old,
            "value_norm_before": before["value_norm"],
            "value_norm_after": after["value_norm"],
            "value_rms_before": before["value_rms"],
            "value_rms_after": after["value_rms"],
            "online_value_opt_steps": max(1, self.prototype_opt_steps),
            "online_value_opt_lr": self.prototype_opt_lr,
            "replay_size": len(validation_replay),
            "replay_batch_size_for_objective": len(replay),
            "warmup_batches_seen": self.warmup_batches_seen,
            **rebase_result,
        }
        return result

    def optimize_online_keys_values(
        self,
        recent: Sequence[AnchorRecord],
        replay: Sequence[AnchorRecord],
        validation_replay: Sequence[AnchorRecord],
        rebase_callback=None,
    ) -> Dict:
        """Jointly optimize all fixed-capacity online keys and values.

        The candidate-free continual path uses the same equal-sized
        recent/replay objective as recent_replay. A complete trial bank is
        evaluated with the existing separate retrieval and is committed only
        together with an accepted shadow frequency rebase.
        """

        old_keys, old_values, valid_slots = self.adapter.make_online_bank()
        if old_keys.shape[1] == 0:
            return {
                "candidate_id": -1,
                "distill_mode": self.distill_mode,
                "online_value_training": self.online_value_training,
                "online_value_update_attempted": False,
                "online_value_update_accepted": False,
                "accepted": False,
                "online_count": self.adapter.online_count,
                "replay_size": len(validation_replay),
            }
        before = self._online_memory_metrics(
            recent, replay, old_keys, old_values
        )
        objective_before = (
            0.5 * before["recent_mse"] + 0.5 * before["replay_mse"]
            if replay
            else before["recent_mse"]
        )
        trial_keys = torch.nn.Parameter(old_keys.detach().clone())
        trial_values = torch.nn.Parameter(old_values.detach().clone())
        optimizer = torch.optim.Adam(
            [trial_keys, trial_values], lr=self.prototype_opt_lr
        )
        with torch.enable_grad():
            for _ in range(max(1, self.prototype_opt_steps)):
                optimizer.zero_grad(set_to_none=True)
                recent_loss = self._joint_memory_training_loss(
                    recent, trial_keys, trial_values
                )
                if replay:
                    replay_loss = self._joint_memory_training_loss(
                        replay, trial_keys, trial_values
                    )
                    objective = 0.5 * recent_loss + 0.5 * replay_loss
                else:
                    objective = recent_loss
                objective.backward()
                optimizer.step()
                with torch.no_grad():
                    trial_keys.copy_(F.normalize(trial_keys, p=2, dim=-1))
        trial_keys_normalized = F.normalize(trial_keys.detach(), p=2, dim=-1)
        after = self._online_memory_metrics(
            recent, replay, trial_keys_normalized, trial_values.detach()
        )
        objective_after = (
            0.5 * after["recent_mse"] + 0.5 * after["replay_mse"]
            if replay
            else after["recent_mse"]
        )

        validation_old = self._replay_loss_with_adapter(
            validation_replay, self.adapter
        )
        rebase_result = {}
        if rebase_callback is not None:
            rebase_result = dict(
                rebase_callback(
                    updated_keys=trial_keys_normalized,
                    updated_values=trial_values.detach(),
                    replay=validation_replay,
                    recent_records=recent,
                    baseline_loss=validation_old,
                )
                or {}
            )
            accepted = bool(rebase_result.get("accepted", False))
        else:
            validation_new = self._replay_loss_with_bank(
                validation_replay,
                trial_keys_normalized,
                trial_values.detach(),
            )
            accepted = bool(validation_new < validation_old)
            rebase_result = {
                "rebase_attempted": False,
                "replay_old_mse": validation_old,
                "replay_new_mse": validation_new,
            }

        if accepted:
            with torch.no_grad():
                # valid_slots is ordered exactly as make_online_bank's
                # returned bank; in this mode all 16 slots are populated.
                self.adapter.online_keys.index_copy_(
                    1, valid_slots, trial_keys_normalized
                )
                self.adapter.online_values.index_copy_(
                    1, valid_slots, trial_values.detach()
                )
            self.value_update_count += 1

        key_drift = self._key_drift_stats(old_keys, trial_keys_normalized)
        pair_before = self._key_cosine_stats(old_keys)
        pair_after = self._key_cosine_stats(trial_keys_normalized)
        result = {
            "candidate_id": int(recent[-1].sample_id) if recent else -1,
            "distill_mode": self.distill_mode,
            "distill_coherence": 0.0,
            "baseline_replay_mse": validation_old,
            "candidate_replay_mse": float(
                rebase_result.get("replay_new_mse", validation_old)
            ),
            "best_replay_mse": float(
                rebase_result.get("replay_new_mse", validation_old)
            ),
            "online_value_training": self.online_value_training,
            "online_value_update_attempted": True,
            "online_value_update_accepted": accepted,
            "accepted": accepted,
            "value_update_count": self.value_update_count,
            "online_count": self.adapter.online_count,
            "recent_mse_before": before["recent_mse"],
            "recent_mse_after": after["recent_mse"],
            "replay_mse_before": before["replay_mse"],
            "replay_mse_after": after["replay_mse"],
            "memory_objective_before": objective_before,
            "memory_objective_after": objective_after,
            "replay_old_mse": validation_old,
            "value_norm_before": before["value_norm"],
            "value_norm_after": after["value_norm"],
            "value_rms_before": before["value_rms"],
            "value_rms_after": after["value_rms"],
            "online_value_opt_steps": max(1, self.prototype_opt_steps),
            "online_value_opt_lr": self.prototype_opt_lr,
            "replay_size": len(validation_replay),
            "replay_batch_size_for_objective": len(replay),
            "warmup_batches_seen": self.warmup_batches_seen,
            "key_drift_mean_cosine": key_drift["key_drift_mean_cosine"],
            "key_drift_min_cosine": key_drift["key_drift_min_cosine"],
            "key_drift_max_cosine": key_drift["key_drift_max_cosine"],
            "key_pairwise_mean_before": pair_before["pairwise_mean"],
            "key_pairwise_min_before": pair_before["pairwise_min"],
            "key_pairwise_max_before": pair_before["pairwise_max"],
            "key_pairwise_mean_after": pair_after["pairwise_mean"],
            "key_pairwise_min_after": pair_after["pairwise_min"],
            "key_pairwise_max_after": pair_after["pairwise_max"],
            **rebase_result,
        }
        return result

    @torch.no_grad()
    def _replay_loss_with_bank(
        self,
        records: Sequence[AnchorRecord],
        online_keys: torch.Tensor,
        online_values: torch.Tensor,
    ) -> float:
        if not records:
            return float("inf")
        return float(
            self._joint_memory_training_loss(
                records, online_keys, online_values
            ).item()
        )

    @torch.no_grad()
    def _replay_loss_with_values(
        self,
        records: Sequence[AnchorRecord],
        online_values: torch.Tensor,
    ) -> float:
        if not records:
            return float("inf")
        return float(self._value_training_loss(records, online_values).item())

    def _replacement_available(self) -> bool:
        """Whether another post-fill replacement may be proposed."""

        if not self.replacement_enabled:
            return False
        if self.online_update_strategy not in {
            "legacy", "warmup_then_replace", "fifo_replace", "most_similar_replace"
        }:
            return False
        return (
            self.online_max_replacements < 0
            or self.replacement_count < self.online_max_replacements
        )

    @torch.no_grad()
    def observe_adapter_update(self) -> None:
        """Record replay loss after selected updates following first replacement.

        This is a diagnostic hook only: it does not alter the adapter, bank,
        replay contents, or acceptance logic.
        """

        active = self._active_first_replacement_trace
        if active is None:
            return
        next_step = int(active["next_adapter_update"])
        if next_step >= 8:
            return
        next_step += 1
        active["next_adapter_update"] = next_step
        if next_step not in {1, 4, 8}:
            return
        bank_keys, bank_values, _ = self.adapter.make_online_bank()
        replay_mse = self._replay_loss(
            active["replay"], bank_keys, bank_values
        )
        active["trace"]["adapter_update_checkpoints"].append(
            {
                "adapter_update": next_step,
                "replay_mse": replay_mse,
            }
        )

    @staticmethod
    def _most_similar_pair(bank_keys: torch.Tensor) -> Tuple[int, int]:
        """Find the globally most redundant slot pair without a threshold."""

        if bank_keys.shape[1] < 2:
            raise ValueError("At least two online prototypes are required.")
        normalized = F.normalize(bank_keys, p=2, dim=-1)
        similarity = torch.einsum("vnd,vmd->vnm", normalized, normalized)
        similarity = similarity.mean(dim=0)
        similarity.fill_diagonal_(-float("inf"))
        flat_index = int(torch.argmax(similarity).item())
        first, second = divmod(flat_index, similarity.shape[1])
        return (first, second) if first < second else (second, first)

    @torch.no_grad()
    def _evaluate_candidate(
        self,
        candidate_key: torch.Tensor,
        candidate_value: torch.Tensor,
        coherence: float,
        candidate_id: int,
        replay: Sequence[AnchorRecord],
        rebase_callback=None,
        rebase_records: Optional[Sequence[AnchorRecord]] = None,
    ) -> Dict:
        """Evaluate and optionally commit one candidate on held-out replay."""

        current_keys, current_values, valid_slots = (
            self.adapter.make_online_bank()
        )
        baseline_loss = self._replay_loss(replay, current_keys, current_values)

        accepted = False
        replacement_slot: Optional[int] = None
        best_loss = baseline_loss
        candidate_loss = baseline_loss
        nearest_pair = None
        replacement_key_similarity = None
        replacement_old_value_norm = None
        replacement_new_value_norm = None
        applied_value_norm = None
        first_replacement_trace = None
        if self.adapter.online_count < self.adapter.n_online:
            expanded_keys, expanded_values, _ = self.adapter.make_online_bank(
                candidate_key=candidate_key,
                candidate_value=candidate_value,
            )
            candidate_loss = self._replay_loss(
                replay, expanded_keys, expanded_values
            )
            if candidate_loss < baseline_loss:
                best_loss = candidate_loss
                accepted = True
        elif self._replacement_available():
            expanded_keys, expanded_values, valid_slots = (
                self.adapter.make_online_bank(
                    candidate_key=candidate_key,
                    candidate_value=candidate_value,
                )
            )
            candidate_index = expanded_keys.shape[1] - 1
            if self.online_update_strategy == "legacy":
                # Preserve the historical closest-pair competition for old
                # commands that do not opt into one of the new strategies.
                nearest_pair = self._most_similar_pair(expanded_keys)
                remove_indices = nearest_pair
            else:
                candidate_device = F.normalize(
                    candidate_key.to(expanded_keys.device), p=2, dim=-1
                )
                if self.online_update_strategy == "fifo_replace":
                    oldest_relative = int(
                        torch.argmin(
                            self.adapter.online_sample_ids[valid_slots]
                        ).item()
                    )
                    remove_indices = (oldest_relative,)
                else:
                    similarities = (
                        self.adapter.online_keys[:, valid_slots]
                        * candidate_device.unsqueeze(1)
                    ).sum(dim=-1).mean(dim=0)
                    nearest_relative = int(torch.argmax(similarities).item())
                    replacement_key_similarity = float(
                        similarities[nearest_relative].item()
                    )
                    remove_indices = (nearest_relative,)
                    nearest_pair = (nearest_relative, candidate_index)
            for remove_index in remove_indices:
                if remove_index == candidate_index:
                    trial_loss = baseline_loss
                else:
                    keep = torch.ones(
                        expanded_keys.shape[1],
                        dtype=torch.bool,
                        device=expanded_keys.device,
                    )
                    keep[remove_index] = False
                    trial_keys = expanded_keys[:, keep]
                    trial_values = expanded_values[:, keep]
                    trial_loss = self._replay_loss(
                        replay, trial_keys, trial_values
                    )
                if trial_loss < best_loss:
                    best_loss = trial_loss
                    candidate_loss = trial_loss
                    replacement_slot = int(valid_slots[remove_index].item())
                    replacement_old_value_norm = float(
                        self.adapter.online_values[:, replacement_slot]
                        .float()
                        .norm()
                        .item()
                    )
                    replacement_new_value_norm = float(
                        candidate_value.float().norm().item()
                    )
                    accepted = True

        rebase_metadata = {}
        if self.distill_mode == "distill_rebase" and rebase_callback is not None:
            # Joint mode evaluates the complete shadow system even when the
            # candidate alone would not pass the legacy replay comparison.
            rebase_result = rebase_callback(
                candidate_key=candidate_key,
                candidate_value=candidate_value,
                replay=replay,
                recent_records=(rebase_records or []),
                baseline_loss=baseline_loss,
            )
            rebase_metadata = dict(rebase_result or {})
            accepted = bool(rebase_metadata.get("accepted", False))
            if accepted:
                best_loss = float(rebase_metadata.get("replay_new_mse", best_loss))
                candidate_loss = float(rebase_metadata.get("candidate_replay_mse", candidate_loss))

        committed_slot = None
        if accepted:
            if (
                replacement_slot is not None
                and self.adapter.utility_router is not None
            ):
                self.adapter.utility_router.invalidate_slot(replacement_slot)
            commit_key = candidate_key
            commit_value = candidate_value
            applied_value_norm = None
            if replacement_slot is not None:
                old_value = self.adapter.online_values[:, replacement_slot].detach()
                if self.online_replace_key:
                    # Legacy replacement commits the complete candidate K/V.
                    commit_key = candidate_key
                    commit_value = candidate_value
                else:
                    # Current ablation keeps the slot address fixed and only
                    # lets its value absorb the accepted candidate.
                    commit_key = self.adapter.online_keys[:, replacement_slot].detach().clone().to(candidate_key.device)
                    alpha = self.online_value_update_alpha
                    commit_value = (1.0 - alpha) * old_value.to(candidate_value.device) + alpha * candidate_value
                applied_value_norm = float(commit_value.float().norm().item())
            committed_slot = self.adapter.commit_candidate(
                commit_key,
                commit_value,
                sample_id=candidate_id,
                replace_slot=replacement_slot,
            )
            if replacement_slot is not None:
                self.replacement_count += 1
                if self.online_value_update_alpha > 0.0:
                    self.value_update_count += 1
                if self.replacement_count == 1:
                    first_replacement_trace = {
                        "replacement_time_step": candidate_id,
                        "replacement_slot": replacement_slot,
                        "key_similarity": replacement_key_similarity,
                        "old_value_norm": replacement_old_value_norm,
                        "new_value_norm": replacement_new_value_norm,
                        "replay_old_mse": baseline_loss,
                        "replay_new_mse": best_loss,
                        "replay_sample_ids": [
                            record.sample_id for record in replay
                        ],
                        "adapter_update_checkpoints": [
                            {
                                "adapter_update": 0,
                                "replay_mse": best_loss,
                            }
                        ],
                    }
                    self._pending_first_replacement_trace = {
                        "trace": first_replacement_trace,
                        "replay": list(replay),
                        "next_adapter_update": 0,
                    }

        return {
            "candidate_id": candidate_id,
            "distill_mode": self.distill_mode,
            "legacy_value_mode": self.legacy_value_mode,
            "distill_coherence": coherence,
            "baseline_replay_mse": baseline_loss,
            "candidate_replay_mse": candidate_loss,
            "replay_old_mse": baseline_loss,
            "replay_new_mse": candidate_loss,
            "best_replay_mse": best_loss,
            "accepted": accepted,
            "committed_slot": committed_slot,
            "nearest_pair": nearest_pair,
            "replacement_key_similarity": replacement_key_similarity,
            "replacement_old_value_norm": replacement_old_value_norm,
            "replacement_new_value_norm": replacement_new_value_norm,
            "online_replace_key": self.online_replace_key,
            "replacement_applied_value_norm": applied_value_norm,
            "value_update_alpha": self.online_value_update_alpha,
            "value_update_count": self.value_update_count,
            "first_replacement_trace": first_replacement_trace,
            "online_count": self.adapter.online_count,
            "replay_size": len(replay),
            "delayed_admission": self.delayed_admission_enabled,
            "online_update_strategy": self.online_update_strategy,
            "replacement_count": self.replacement_count,
            "warmup_batches_seen": self.warmup_batches_seen,
            **rebase_metadata,
        }

    def _make_pending_candidate(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        recent: Sequence[AnchorRecord],
        frequency_delta: Optional[torch.Tensor] = None,
        candidate_delta: Optional[torch.Tensor] = None,
        teacher_prediction: Optional[torch.Tensor] = None,
    ) -> Dict:
        candidate_key, candidate_value, coherence = self.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            frequency_delta,
            candidate_delta=candidate_delta,
            teacher_prediction=teacher_prediction,
        )
        metadata = dict(self.last_distill_metadata)
        sample_index = int(metadata.get("initial_sample_index", len(recent) - 1))
        return {
            "candidate_key": candidate_key.detach().float().cpu(),
            "candidate_value": candidate_value.detach().float().cpu(),
            "coherence": coherence,
            "candidate_id": recent[sample_index].sample_id,
            "origin_sample_ids": [record.sample_id for record in recent],
            "metadata": metadata,
        }

    @torch.no_grad()
    def process_delayed_batch(
        self,
        query: torch.Tensor,
        y_base: torch.Tensor,
        y_gt: torch.Tensor,
        source_delta: torch.Tensor,
        frequency_delta: Optional[torch.Tensor] = None,
        candidate_delta: Optional[torch.Tensor] = None,
        enc_history: Optional[torch.Tensor] = None,
        teacher_prediction: Optional[torch.Tensor] = None,
        rebase_callback=None,
    ) -> Optional[Dict]:
        """Process labels, optionally validating the prior pending candidate."""

        recent = self._make_recent_records(
            query, y_base, y_gt, source_delta, frequency_delta, enc_history
        )
        # Labels are computed against the bank available for this forecast.
        # A candidate admitted below must not retroactively supervise it.
        utility_labels = None
        if self.utility_routing_enabled and self.utility_router is not None:
            utility_labels = self.adapter.oracle_online_labels(
                query=query,
                y_base=y_base,
                y_gt=y_gt,
                source_delta=source_delta,
            )
        result: Optional[Dict]
        warmup_active = (
            self.online_update_strategy
            in {"warmup_then_stop", "warmup_then_replace"}
            and self.warmup_batches_seen < self.online_warmup_batches
        )
        if self.delayed_admission_enabled:
            result = None
            if self.pending_candidate is not None and not warmup_active:
                origin_ids = set(self.pending_candidate["origin_sample_ids"])
                historical_anchors = [
                    record
                    for record in self.anchors.records
                    if record.sample_id not in origin_ids
                ]
                replay = self._deduplicate(recent, historical_anchors)
                result = self._evaluate_candidate(
                    candidate_key=self.pending_candidate["candidate_key"],
                    candidate_value=self.pending_candidate["candidate_value"],
                    coherence=float(self.pending_candidate["coherence"]),
                    candidate_id=int(self.pending_candidate["candidate_id"]),
                    replay=replay,
                    rebase_callback=rebase_callback,
                    rebase_records=recent,
                )
                result.update(self.pending_candidate.get("metadata", {}))
                result.update(
                    {
                        "origin_batch_first_id": min(origin_ids),
                        "origin_batch_last_id": max(origin_ids),
                        "validation_batch_first_id": recent[0].sample_id,
                        "validation_batch_last_id": recent[-1].sample_id,
                        "excluded_origin_count": len(origin_ids),
                    }
                )
            if warmup_active:
                self.pending_candidate = None
            else:
                can_propose = (
                    self.adapter.online_count < self.adapter.n_online
                    or self._replacement_available()
                )
                self.pending_candidate = (
                    self._make_pending_candidate(
                        query,
                        y_base,
                        y_gt,
                        source_delta,
                        recent,
                        frequency_delta,
                        candidate_delta=candidate_delta,
                        teacher_prediction=teacher_prediction,
                    )
                    if can_propose
                    else None
                )
        elif warmup_active:
            # During warmup the frequency adapter still updates in the caller,
            # while anchors are retained but no online candidate is generated.
            result = None
        else:
            bank_full = self.adapter.online_count >= self.adapter.n_online
            if bank_full and self.online_value_training != "none":
                # Once all slots are populated, fixed-capacity continual
                # modes never create or replace prototypes.  They optimize
                # only the existing values using recent labels and (for the
                # replay variant) an equally sized diverse historical sample.
                replay_batch = self._equal_replay_records(recent)
                validation_replay = list(self.anchors.records)
                if not validation_replay:
                    validation_replay = replay_batch or list(recent)
                result = self.optimize_online_values(
                    recent=recent,
                    replay=replay_batch,
                    validation_replay=validation_replay,
                    rebase_callback=rebase_callback,
                )
            else:
                can_propose = (
                    self.adapter.online_count < self.adapter.n_online
                    or self._replacement_available()
                )
                if not can_propose and (
                    self.historical_replay_only
                    or self.stop_when_full
                    or self.online_update_strategy == "stop_when_full"
                    or self.online_max_replacements == 0
                    or (
                        self.online_max_replacements >= 0
                        and self.replacement_count >= self.online_max_replacements
                    )
                ):
                    # A fixed full bank cannot accept another candidate. Keep
                    # updating anchors but stop candidate generation/training.
                    result = None
                else:
                    pending = self._make_pending_candidate(
                        query,
                        y_base,
                        y_gt,
                        source_delta,
                        recent,
                        frequency_delta,
                        candidate_delta=candidate_delta,
                        teacher_prediction=teacher_prediction,
                    )
                    if self.diverse_replay_only:
                        replay = self._diverse_replay_with_recent(recent)
                    elif self.historical_replay_only:
                        replay = list(self.anchors.records)
                    else:
                        replay = self._deduplicate(recent, self.anchors.records)
                    result = self._evaluate_candidate(
                        candidate_key=pending["candidate_key"],
                        candidate_value=pending["candidate_value"],
                        coherence=float(pending["coherence"]),
                        candidate_id=int(pending["candidate_id"]),
                        replay=replay,
                        rebase_callback=rebase_callback,
                        rebase_records=recent,
                    )
                    result.update(pending.get("metadata", {}))
        self.warmup_batches_seen += 1
        removed_anchor_ids = []
        for record in recent:
            removed_id = self.anchors.add(record)
            if removed_id is not None:
                removed_anchor_ids.append(removed_id)

        if utility_labels is not None:
            self.utility_router.add(
                query=query,
                labels=utility_labels,
                sample_ids=[record.sample_id for record in recent],
            )
            if result is not None:
                result["utility_label_noop_fraction"] = float(
                    utility_labels.lt(0).float().mean().item()
                )
                result["utility_label_online_fraction"] = float(
                    utility_labels.ge(0).float().mean().item()
                )
        if result is not None:
            result["replay_mode"] = (
                "diverse_filtered"
                if self.diverse_replay_only
                else "historical_only"
                if self.historical_replay_only
                else "recent_plus_historical"
            )
            result["anchor_size"] = len(self.anchors)
            result["removed_anchor_ids"] = removed_anchor_ids
            self.update_history.append(result)
            if (
                result.get("first_replacement_trace") is not None
                and self._pending_first_replacement_trace is not None
            ):
                self._active_first_replacement_trace = (
                    self._pending_first_replacement_trace
                )
                self._pending_first_replacement_trace = None
        return result

    def state_dict(self) -> Dict:
        return {
            "memory_semantics": "stable_source_residual_v4",
            "replacement_strategy": self.online_update_strategy,
            "online_gate_enabled": self.adapter.online_gate_enabled,
            "distill_mode": self.distill_mode,
            "legacy_value_mode": self.legacy_value_mode,
            "replacement_enabled": self.replacement_enabled,
            "delayed_admission_enabled": self.delayed_admission_enabled,
            "utility_routing_enabled": self.utility_routing_enabled,
            "unified_retrieval_enabled": self.adapter.unified_retrieval_enabled,
            "historical_replay_only": self.historical_replay_only,
            "diverse_replay_only": self.diverse_replay_only,
            "stop_when_full": self.stop_when_full,
            "online_update_strategy": self.online_update_strategy,
            "online_warmup_batches": self.online_warmup_batches,
            "online_max_replacements": self.online_max_replacements,
            "online_value_update_alpha": self.online_value_update_alpha,
            "online_value_training": self.online_value_training,
            "warmup_batches_seen": self.warmup_batches_seen,
            "replacement_count": self.replacement_count,
            "value_update_count": self.value_update_count,
            "prototype_opt_steps": self.prototype_opt_steps,
            "prototype_opt_lr": self.prototype_opt_lr,
            "next_sample_id": self.next_sample_id,
            "anchors": self.anchors.state_dict(),
            "utility_routing": (
                self.utility_router.state_dict()
                if self.utility_router is not None
                else None
            ),
            "update_history": self.update_history,
            "pending_candidate": self.pending_candidate,
        }

    def load_state_dict(self, state: Dict) -> None:
        semantics = state.get("memory_semantics")
        if semantics not in {None, "stable_source_residual_v4"}:
            raise ValueError(f"Unsupported memory semantics: {semantics}")
        if bool(state.get("online_gate_enabled", False)) != (
            self.adapter.online_gate_enabled
        ):
            raise ValueError(
                "Online gate setting mismatch: "
                f"{state.get('online_gate_enabled', False)} != "
                f"{self.adapter.online_gate_enabled}"
            )
        if bool(state.get("unified_retrieval_enabled", False)) != (
            self.adapter.unified_retrieval_enabled
        ):
            raise ValueError("Unified retrieval setting mismatch.")
        if bool(state.get("stop_when_full", False)) != self.stop_when_full:
            raise ValueError("Stop-when-full setting mismatch.")
        state_strategy = state.get("online_update_strategy", state.get("replacement_strategy", "legacy"))
        if state_strategy == "closest_pair_replay":
            state_strategy = "legacy"
        if state_strategy != self.online_update_strategy:
            raise ValueError("Online update strategy mismatch.")
        if int(state.get("online_warmup_batches", self.online_warmup_batches)) != self.online_warmup_batches:
            raise ValueError("Online warmup setting mismatch.")
        if int(state.get("online_max_replacements", -1)) != self.online_max_replacements:
            raise ValueError("Online maximum replacement setting mismatch.")
        state_alpha = float(state.get("online_value_update_alpha", 1.0))
        if abs(state_alpha - self.online_value_update_alpha) > 1e-12:
            raise ValueError("Online value update alpha mismatch.")
        if state.get("online_value_training", "none") != self.online_value_training:
            raise ValueError("Online value training setting mismatch.")
        if bool(state.get("historical_replay_only", False)) != (
            self.historical_replay_only
        ):
            raise ValueError("Historical replay setting mismatch.")
        if bool(state.get("diverse_replay_only", False)) != (
            self.diverse_replay_only
        ):
            raise ValueError("Diverse replay setting mismatch.")
        if self.distill_mode in self.OPTIMIZED_DISTILL_MODES:
            if int(state.get("prototype_opt_steps", -1)) != self.prototype_opt_steps:
                raise ValueError("Prototype optimization step mismatch.")
            if float(state.get("prototype_opt_lr", -1.0)) != self.prototype_opt_lr:
                raise ValueError("Prototype optimization LR mismatch.")
        if state.get("legacy_value_mode", "final_minus_base") != (
            self.legacy_value_mode
        ):
            raise ValueError("Legacy value mode mismatch.")
        if state["distill_mode"] != self.distill_mode:
            raise ValueError(
                f"Distillation mode mismatch: {state['distill_mode']} != "
                f"{self.distill_mode}"
            )
        if bool(state.get("replacement_enabled", True)) != self.replacement_enabled:
            raise ValueError(
                "Replacement setting mismatch: "
                f"{state.get('replacement_enabled', True)} != "
                f"{self.replacement_enabled}"
            )
        if bool(state.get("delayed_admission_enabled", False)) != (
            self.delayed_admission_enabled
        ):
            raise ValueError(
                "Delayed admission setting mismatch: "
                f"{state.get('delayed_admission_enabled', False)} != "
                f"{self.delayed_admission_enabled}"
            )
        if bool(state.get("utility_routing_enabled", False)) != (
            self.utility_routing_enabled
        ):
            raise ValueError(
                "Utility routing setting mismatch: "
                f"{state.get('utility_routing_enabled', False)} != "
                f"{self.utility_routing_enabled}"
            )
        self.next_sample_id = int(state["next_sample_id"])
        self.warmup_batches_seen = int(state.get("warmup_batches_seen", 0))
        self.replacement_count = int(state.get("replacement_count", 0))
        self.value_update_count = int(state.get("value_update_count", self.replacement_count if self.online_value_update_alpha > 0 else 0))
        self.anchors.load_state_dict(state["anchors"])
        if self.utility_router is not None:
            utility_state = state.get("utility_routing")
            if utility_state is None:
                raise ValueError("Missing utility routing state.")
            self.utility_router.load_state_dict(utility_state)
        self.update_history = list(state["update_history"])
        self.pending_candidate = state.get("pending_candidate")
