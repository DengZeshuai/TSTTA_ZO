import unittest
import sys
import types

import torch
from torch.utils.data import Dataset

try:
    import seaborn  # noqa: F401
except ModuleNotFoundError:
    sys.modules["seaborn"] = types.ModuleType("seaborn")

from tta.tpa_memory import (
    AnchorRecord,
    DiverseOnlineAnchorBuffer,
    TPAOnlineMemory,
    TPAPrototypeAdapter,
    UtilityRoutingMemory,
)
from datasets.loader import SequentialSplitDataset


class TinyForecastDataset(Dataset):
    def __init__(self, values):
        self.values = values
        self.seq_len = 2
        self.pred_len = 1

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return self.values[index]


def make_record(sample_id, query, error):
    return AnchorRecord(
        sample_id=sample_id,
        query=torch.tensor(query, dtype=torch.float32).view(1, -1),
        y_base=torch.zeros(2, 1),
        y_gt=torch.zeros(2, 1),
        source_delta=torch.zeros(2, 1),
        base_error=error,
    )


class DiverseAnchorBufferTest(unittest.TestCase):
    def test_nearest_pair_discards_easier_record(self):
        buffer = DiverseOnlineAnchorBuffer(capacity=2)
        buffer.add(make_record(0, [1.0, 0.0], 1.0))
        buffer.add(make_record(1, [0.999, 0.001], 2.0))
        removed = buffer.add(make_record(2, [-1.0, 0.0], 0.5))
        self.assertEqual(removed, 0)
        self.assertEqual({record.sample_id for record in buffer.records}, {1, 2})

    def test_loads_legacy_adapter_delta_field(self):
        state = make_record(0, [1.0, 0.0], 1.0).state_dict()
        state["adapter_delta"] = state.pop("source_delta")
        restored = AnchorRecord.from_state_dict(state)
        self.assertTrue(torch.equal(restored.source_delta, torch.zeros(2, 1)))


class UtilityRoutingTest(unittest.TestCase):
    def test_nearest_support_and_explicit_noop(self):
        router = UtilityRoutingMemory(n_var=1, feature_dim=2, capacity=4)
        query = torch.tensor(
            [[[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float32
        )
        labels = torch.tensor([[0], [-1]], dtype=torch.long)
        router.add(query, labels, sample_ids=[0, 1])
        predicted, similarity, used = router.predict(
            torch.tensor(
                [[[0.9, 0.1]], [[0.1, 0.9]]], dtype=torch.float32
            ),
            online_valid=torch.tensor([True]),
        )
        self.assertEqual(predicted[:, 0].tolist(), [0, -1])
        self.assertTrue(torch.all(used))
        self.assertGreater(float(similarity.min()), 0.0)

    def test_invalidated_slot_is_not_retrieved(self):
        router = UtilityRoutingMemory(n_var=1, feature_dim=2, capacity=4)
        router.add(
            torch.tensor([[[1.0, 0.0]]]),
            torch.tensor([[0]]),
            sample_ids=[0],
        )
        router.invalidate_slot(0)
        labels, _, used = router.predict(
            torch.tensor([[[1.0, 0.0]]]),
            online_valid=torch.tensor([False]),
        )
        self.assertEqual(labels.item(), -1)
        self.assertFalse(used.item())

    def test_adapter_oracle_can_choose_noop_or_slot(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=2,
            feature_dim=2,
            utility_routing_enabled=True,
            online_gate_enabled=True,
        )
        with torch.no_grad():
            adapter.commit_candidate(
                key=torch.tensor([[1.0, 0.0]]),
                value=torch.ones(1, 2),
                sample_id=0,
            )
            adapter.commit_candidate(
                key=torch.tensor([[0.0, 1.0]]),
                value=torch.zeros(1, 2),
                sample_id=1,
            )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.ones(2, 2, 1)
        source_delta = torch.zeros_like(y_base)
        labels = adapter.oracle_online_labels(
            query=query,
            y_base=y_base,
            y_gt=torch.full((2, 2, 1), 2.0),
            source_delta=source_delta,
        )
        self.assertEqual(labels[:, 0].tolist(), [0, -1])


class DistillationTest(unittest.TestCase):
    def setUp(self):
        self.adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
        )

    def test_mean_only_averages_sample_dimension(self):
        memory = TPAOnlineMemory(self.adapter, distill_mode="mean")
        query = torch.tensor([[[1.0, 0.0]], [[0.8, 0.6]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.tensor([[[1.0], [3.0]], [[5.0], [7.0]]])
        _, value, coherence = memory.distill_candidate(
            query, y_base, y_gt, torch.zeros_like(y_gt)
        )
        self.assertTrue(torch.allclose(value, torch.tensor([[3.0, 5.0]])))
        self.assertNotEqual(float(value[0, 0]), float(value[0, 1]))
        self.assertGreater(coherence, 0.0)

    def test_query_weighting_is_per_variable_across_samples(self):
        memory = TPAOnlineMemory(
            self.adapter, distill_mode="query_weighted"
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.tensor([[[1.0], [2.0]], [[9.0], [10.0]]])
        source_delta = torch.zeros_like(y_gt)
        key, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        similarity = torch.einsum("mvd,vd->mv", query, key)
        weights = torch.softmax(self.adapter.temperature * similarity, dim=0)
        expected = torch.einsum(
            "mv,mhv->vh", weights, y_gt - y_base - source_delta
        )
        self.assertTrue(torch.allclose(value, expected))
        self.assertEqual(tuple(value.shape), (1, 2))

    def test_candidate_is_admitted_only_when_replay_improves(self):
        with torch.no_grad():
            self.adapter.static_keys.fill_(-1.0)
            self.adapter.static_values.zero_()
        memory = TPAOnlineMemory(self.adapter, distill_mode="mean")
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.zeros(1, 2, 1)
        y_gt = torch.ones(1, 2, 1)
        result = memory.process_delayed_batch(
            query=query,
            y_base=y_base,
            y_gt=y_gt,
            source_delta=torch.zeros_like(y_gt),
        )
        self.assertTrue(result["accepted"])
        self.assertLess(
            result["best_replay_mse"], result["baseline_replay_mse"]
        )
        self.assertEqual(self.adapter.online_count, 1)

    def test_diverse_replay_filters_recent_before_admission(self):
        memory = TPAOnlineMemory(
            self.adapter,
            anchor_capacity=2,
            distill_mode="mean",
            diverse_replay_only=True,
        )
        query = torch.tensor(
            [[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]]
        )
        y_base = torch.zeros(3, 2, 1)
        y_gt = torch.tensor(
            [[[1.0], [1.0]], [[2.0], [2.0]], [[3.0], [3.0]]]
        )
        result = memory.process_delayed_batch(
            query, y_base, y_gt, torch.zeros_like(y_gt)
        )
        self.assertEqual(result["replay_mode"], "diverse_filtered")
        self.assertEqual(result["replay_size"], 2)
        self.assertEqual(len(memory.anchors), 2)

    def test_replay_selection_modes_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            TPAOnlineMemory(
                self.adapter,
                historical_replay_only=True,
                diverse_replay_only=True,
            )

    def test_delayed_candidate_is_validated_on_next_batch(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=2,
            feature_dim=2,
            online_gate_enabled=True,
        )
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="mean",
            delayed_admission_enabled=True,
        )
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.ones(1, 2, 1)
        y_gt = torch.full((1, 2, 1), 2.0)
        source_delta = torch.zeros_like(y_gt)

        first = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertIsNone(first)
        self.assertEqual(adapter.online_count, 0)

        second = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertTrue(second["accepted"])
        self.assertEqual(second["candidate_id"], 0)
        self.assertEqual(second["validation_batch_first_id"], 1)
        self.assertEqual(second["replay_size"], 1)
        self.assertEqual(second["excluded_origin_count"], 1)
        self.assertEqual(adapter.online_count, 1)

        third = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertEqual(third["candidate_id"], 1)
        self.assertEqual(third["validation_batch_first_id"], 2)
        self.assertEqual(third["replay_size"], 2)

    def test_delayed_candidate_is_rejected_when_next_batch_worsens(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            online_gate_enabled=True,
        )
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="mean",
            delayed_admission_enabled=True,
        )
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.ones(1, 2, 1)
        source_delta = torch.zeros_like(y_base)
        self.assertIsNone(
            memory.process_delayed_batch(
                query,
                y_base,
                torch.full_like(y_base, 2.0),
                source_delta,
            )
        )
        result = memory.process_delayed_batch(
            query,
            y_base,
            torch.zeros_like(y_base),
            source_delta,
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(adapter.online_count, 0)
        self.assertGreaterEqual(
            result["best_replay_mse"], result["baseline_replay_mse"]
        )

    def test_multivariate_input_selects_only_forecast_targets(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=2,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            target_start_idx=3,
        )
        adapter.online_mode = True
        x = torch.randn(3, 4, 7)
        y_base = torch.randn(3, 2, 2)
        y_final, details = adapter.forward_with_details(y_base, x)
        self.assertEqual(tuple(y_final.shape), (3, 2, 2))
        self.assertEqual(tuple(details["query"].shape), (3, 2, 2))
        self.assertEqual(tuple(details["source_delta"].shape), (3, 2, 2))
        self.assertEqual(tuple(details["online_delta"].shape), (3, 2, 2))
        self.assertEqual(tuple(details["frequency_delta"].shape), (3, 2, 2))

    def test_candidate_value_is_stable_source_relative_residual(self):
        memory = TPAOnlineMemory(self.adapter, distill_mode="mean")
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.tensor([[[2.0], [4.0]]])
        source_delta = torch.tensor([[[0.5], [1.5]]])
        y_gt = torch.tensor([[[5.0], [9.0]]])
        _, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        self.assertTrue(torch.equal(value, torch.tensor([[2.5, 3.5]])))

    def test_fixed_online_gate_closes_on_low_similarity(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            online_gate_enabled=True,
        )
        online_delta, gate, similarity_factor, _ = adapter.apply_online_gate(
            y_base=torch.ones(1, 2, 1),
            source_delta=torch.zeros(1, 2, 1),
            online_delta_raw=torch.ones(1, 2, 1),
            online_similarity=torch.tensor([[-0.2]]),
        )
        self.assertTrue(torch.equal(similarity_factor, torch.zeros_like(gate)))
        self.assertTrue(torch.equal(gate, torch.zeros_like(gate)))
        self.assertTrue(torch.equal(online_delta, torch.zeros_like(online_delta)))

    def test_fixed_online_gate_limits_correction_norm(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            online_gate_enabled=True,
        )
        online_delta, gate, similarity_factor, norm_factor = (
            adapter.apply_online_gate(
                y_base=torch.ones(1, 2, 1),
                source_delta=torch.zeros(1, 2, 1),
                online_delta_raw=torch.full((1, 2, 1), 3.0),
                online_similarity=torch.ones(1, 1),
            )
        )
        self.assertTrue(torch.allclose(similarity_factor, torch.ones(1, 1)))
        self.assertTrue(torch.allclose(norm_factor, torch.full((1, 1), 0.25)))
        self.assertTrue(torch.allclose(gate, torch.full((1, 1), 0.25)))
        self.assertTrue(
            torch.allclose(online_delta, torch.full((1, 2, 1), 0.75))
        )

    def test_gated_replay_uses_the_same_fixed_formula(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            online_gate_enabled=True,
        )
        memory = TPAOnlineMemory(adapter, distill_mode="mean")
        record = AnchorRecord(
            sample_id=0,
            query=torch.tensor([[1.0, 0.0]]),
            y_base=torch.ones(2, 1),
            y_gt=torch.full((2, 1), 2.0),
            source_delta=torch.zeros(2, 1),
            base_error=1.0,
        )
        loss = memory._replay_loss(
            [record],
            bank_keys=torch.tensor([[[1.0, 0.0]]]),
            bank_values=torch.full((1, 1, 2), 3.0),
        )
        self.assertAlmostEqual(loss, 0.0625, places=6)

    def test_frequency_only_mode_has_no_prototype_correction(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
            bank_mode="frequency_only",
        )
        bank_keys, bank_values = adapter.make_bank()
        self.assertEqual(tuple(bank_keys.shape), (1, 0, 2))
        self.assertEqual(tuple(bank_values.shape), (1, 0, 2))
        query = torch.randn(3, 1, 2)
        correction = adapter.retrieve_from_query(query)
        self.assertTrue(torch.equal(correction, torch.zeros_like(correction)))

    def test_full_bank_is_frozen_when_replacement_is_disabled(self):
        with torch.no_grad():
            self.adapter.commit_candidate(
                key=torch.tensor([[1.0, 0.0]]),
                value=torch.tensor([[1.0, 1.0]]),
                sample_id=0,
            )
        original_ids = self.adapter.online_sample_ids.clone()
        original_keys = self.adapter.online_keys.clone()
        memory = TPAOnlineMemory(
            self.adapter,
            distill_mode="mean",
            replacement_enabled=False,
        )
        result = memory.process_delayed_batch(
            query=torch.tensor([[[0.0, 1.0]]]),
            y_base=torch.zeros(1, 2, 1),
            y_gt=torch.ones(1, 2, 1),
            source_delta=torch.zeros(1, 2, 1),
        )
        self.assertFalse(result["accepted"])
        self.assertTrue(torch.equal(self.adapter.online_sample_ids, original_ids))
        self.assertTrue(torch.equal(self.adapter.online_keys, original_keys))

    def test_full_bank_replacement_competes_only_with_closest_pair(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=2,
            feature_dim=2,
        )
        with torch.no_grad():
            adapter.commit_candidate(
                key=torch.tensor([[1.0, 0.0]]),
                value=torch.zeros(1, 2),
                sample_id=0,
            )
            adapter.commit_candidate(
                key=torch.tensor([[0.999, 0.001]]),
                value=torch.zeros(1, 2),
                sample_id=1,
            )
        memory = TPAOnlineMemory(adapter, distill_mode="mean")
        result = memory.process_delayed_batch(
            query=torch.tensor([[[0.0, 1.0]]]),
            y_base=torch.zeros(1, 2, 1),
            y_gt=torch.ones(1, 2, 1),
            source_delta=torch.zeros(1, 2, 1),
        )
        self.assertEqual(tuple(result["nearest_pair"]), (0, 1))
        self.assertTrue(result["accepted"])
        self.assertIn(result["committed_slot"], (0, 1))
        self.assertIn(result["candidate_id"], adapter.online_sample_ids.tolist())

    def test_legacy_replacement_commits_candidate_key_and_value(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=1,
            feature_dim=2,
        )
        with torch.no_grad():
            adapter.commit_candidate(
                key=torch.tensor([[1.0, 0.0]]),
                value=torch.zeros(1, 2),
                sample_id=0,
            )
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="mean",
            online_replace_key=True,
        )
        result = memory.process_delayed_batch(
            query=torch.tensor([[[0.0, 1.0]]]),
            y_base=torch.zeros(1, 2, 1),
            y_gt=torch.ones(1, 2, 1),
            source_delta=torch.zeros(1, 2, 1),
        )
        self.assertTrue(result["accepted"])
        self.assertTrue(torch.allclose(
            adapter.online_keys[:, 0], torch.tensor([[0.0, 1.0]])
        ))
        self.assertTrue(torch.allclose(
            adapter.online_values[:, 0], torch.ones(1, 2)
        ))



class OptimizedSeparatePrototypeTest(unittest.TestCase):
    @staticmethod
    def make_adapter(n_online=2):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=n_online,
            feature_dim=2,
            unified_retrieval_enabled=False,
            online_gate_enabled=False,
        )
        with torch.no_grad():
            adapter.static_values.zero_()
        return adapter

    def test_mean_initialization_uses_source_relative_residual(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized_mean",
            prototype_opt_steps=0,
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        source_delta = torch.tensor(
            [[[0.5], [1.0]], [[1.0], [2.0]]]
        )
        y_gt = torch.tensor(
            [[[2.5], [4.0]], [[5.0], [8.0]]]
        )
        key, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        expected_key = torch.nn.functional.normalize(
            query.mean(dim=0), p=2, dim=-1
        )
        expected_value = (y_gt - y_base - source_delta).mean(
            dim=0
        ).permute(1, 0)
        self.assertTrue(torch.allclose(key, expected_key))
        self.assertTrue(torch.allclose(value, expected_value))
        self.assertEqual(
            memory.last_distill_metadata["initializer"],
            "mean_query_mean_source_residual",
        )

    def test_sample_initialization_selects_largest_current_mse(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized_sample",
            prototype_opt_steps=0,
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        source_delta = torch.zeros_like(y_base)
        y_gt = torch.tensor([[[1.0], [1.0]], [[5.0], [7.0]]])
        key, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        self.assertEqual(
            memory.last_distill_metadata["initial_sample_index"], 1
        )
        self.assertTrue(torch.allclose(key, query[1]))
        self.assertTrue(
            torch.allclose(value, (y_gt[1] - y_base[1]).permute(1, 0))
        )

    def test_sample_selection_uses_full_prediction_with_frequency(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized_sample",
            prototype_opt_steps=0,
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        source_delta = torch.zeros_like(y_base)
        y_gt = torch.tensor([[[1.0], [1.0]], [[2.0], [2.0]]])
        frequency_delta = torch.tensor(
            [[[-5.0], [-5.0]], [[2.0], [2.0]]]
        )
        memory.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            frequency_delta=frequency_delta,
        )
        self.assertEqual(
            memory.last_distill_metadata["initial_sample_index"], 0
        )

    def test_optimization_and_replay_diagnostics_are_recorded(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized_mean",
            prototype_opt_steps=10,
            prototype_opt_lr=0.05,
            historical_replay_only=True,
            replacement_enabled=False,
        )
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.zeros(1, 2, 1)
        y_gt = torch.ones(1, 2, 1)
        source_delta = torch.zeros_like(y_gt)
        first = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertFalse(first["accepted"])
        self.assertEqual(first["replay_size"], 0)
        second = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertLessEqual(
            second["recent_mse_after"], second["recent_mse_before"]
        )
        self.assertEqual(
            second["candidate_replay_mse"], second["replay_new_mse"]
        )
        self.assertIn("replay_old_mse", second)
        self.assertIn("candidate_value_rms", second)
        self.assertTrue(second["accepted"])


class OptimizedUnifiedPrototypeTest(unittest.TestCase):
    @staticmethod
    def make_adapter(n_online=2):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=n_online,
            feature_dim=2,
            unified_retrieval_enabled=True,
        )
        with torch.no_grad():
            adapter.static_keys.copy_(
                torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
            )
            adapter.static_values.zero_()
        return adapter

    def test_legacy_mean_requires_unified_retrieval(self):
        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=2,
            feature_dim=2,
            unified_retrieval_enabled=False,
        )
        for mode in ("legacy_mean", "legacy_optimized_mean", "legacy_label_mean"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "unified retrieval"):
                    TPAOnlineMemory(adapter, distill_mode=mode)

    def test_legacy_separate_mean_requires_separate_retrieval(self):
        with self.assertRaisesRegex(ValueError, "separate retrieval"):
            TPAOnlineMemory(
                self.make_adapter(), distill_mode="legacy_separate_mean"
            )

        adapter = TPAPrototypeAdapter(
            window_len=2,
            n_var=1,
            seq_len=4,
            n_static=2,
            n_online=2,
            feature_dim=2,
            unified_retrieval_enabled=False,
        )
        memory = TPAOnlineMemory(
            adapter, distill_mode="legacy_separate_mean"
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.full((2, 2, 1), 100.0)
        source_delta = torch.zeros_like(y_base)
        candidate_delta = torch.tensor(
            [[[1.0], [3.0]], [[5.0], [7.0]]]
        )
        _, value, _ = memory.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            candidate_delta=candidate_delta,
        )
        self.assertTrue(
            torch.equal(
                value, candidate_delta.mean(dim=0).permute(1, 0)
            )
        )

    def test_legacy_separate_value_modes_change_only_value_target(self):
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.full((2, 2, 1), 20.0)
        source_delta = torch.tensor(
            [[[1.0], [2.0]], [[3.0], [4.0]]]
        )
        final_minus_base = torch.tensor(
            [[[10.0], [12.0]], [[14.0], [16.0]]]
        )
        expected = {
            "final_minus_base": torch.tensor([[12.0, 14.0]]),
            "final_minus_base_source": torch.tensor([[10.0, 11.0]]),
            "gt_minus_base_source": torch.tensor([[18.0, 17.0]]),
        }
        for value_mode, expected_value in expected.items():
            with self.subTest(value_mode=value_mode):
                adapter = TPAPrototypeAdapter(
                    window_len=2,
                    n_var=1,
                    seq_len=4,
                    n_static=2,
                    n_online=2,
                    feature_dim=2,
                    unified_retrieval_enabled=False,
                )
                memory = TPAOnlineMemory(
                    adapter,
                    distill_mode="legacy_separate_mean",
                    legacy_value_mode=value_mode,
                )
                _, value, _ = memory.distill_candidate(
                    query,
                    y_base,
                    y_gt,
                    source_delta,
                    candidate_delta=final_minus_base,
                )
                self.assertTrue(torch.equal(value, expected_value))
                self.assertEqual(
                    memory.last_distill_metadata["legacy_value_mode"],
                    value_mode,
                )
                for name in (
                    "candidate_value_mean_abs",
                    "candidate_value_mean_channel_l2",
                    "candidate_value_std",
                    "model_gt_residual_cosine",
                    "model_gt_residual_correlation",
                ):
                    self.assertIn(name, memory.last_distill_metadata)

        with self.assertRaisesRegex(ValueError, "legacy value mode"):
            TPAOnlineMemory(
                TPAPrototypeAdapter(
                    window_len=2,
                    n_var=1,
                    seq_len=4,
                    n_static=2,
                    n_online=2,
                    feature_dim=2,
                    unified_retrieval_enabled=False,
                ),
                distill_mode="legacy_separate_mean",
                legacy_value_mode="unknown",
            )

    def test_legacy_mean_distills_current_model_delta(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(adapter, distill_mode="legacy_mean")
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.full((2, 2, 1), 100.0)
        source_delta = torch.zeros_like(y_base)
        candidate_delta = torch.tensor(
            [[[1.0], [3.0]], [[5.0], [7.0]]]
        )
        key, value, _ = memory.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            candidate_delta=candidate_delta,
        )
        expected_key = torch.nn.functional.normalize(query.mean(dim=0), p=2, dim=-1)
        expected_value = candidate_delta.mean(dim=0).permute(1, 0)
        self.assertTrue(torch.allclose(key, expected_key))
        self.assertTrue(torch.equal(value, expected_value))
        self.assertEqual(
            memory.last_distill_metadata["initializer"],
            "mean_query_mean_current_model_delta",
        )

    def test_legacy_optimized_mean_uses_model_delta_and_optimizes(self):
        adapter = self.make_adapter()
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.zeros(2, 2, 1)
        y_gt = torch.full((2, 2, 1), 2.0)
        source_delta = torch.zeros_like(y_base)
        candidate_delta = torch.tensor(
            [[[0.2], [0.4]], [[0.6], [0.8]]]
        )
        unoptimized = TPAOnlineMemory(
            adapter,
            distill_mode="legacy_optimized_mean",
            prototype_opt_steps=0,
        )
        key, value, _ = unoptimized.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            candidate_delta=candidate_delta,
        )
        expected_key = torch.nn.functional.normalize(
            query.mean(dim=0), p=2, dim=-1
        )
        expected_value = candidate_delta.mean(dim=0).permute(1, 0)
        self.assertTrue(torch.allclose(key, expected_key))
        self.assertTrue(torch.allclose(value, expected_value))
        self.assertEqual(
            unoptimized.last_distill_metadata["initializer"],
            "mean_query_mean_current_model_delta_optimized",
        )

        optimized = TPAOnlineMemory(
            adapter,
            distill_mode="legacy_optimized_mean",
            prototype_opt_steps=10,
            prototype_opt_lr=0.05,
        )
        optimized.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            candidate_delta=candidate_delta,
        )
        metadata = optimized.last_distill_metadata
        self.assertLess(metadata["optimization_final_mse"], metadata["optimization_initial_mse"])
        self.assertEqual(metadata["prototype_opt_steps"], 10)

    def test_legacy_label_mean_distills_ground_truth_base_delta(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter, distill_mode="legacy_label_mean"
        )
        query = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]])
        y_base = torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]])
        y_gt = torch.tensor([[[4.0], [8.0]], [[8.0], [12.0]]])
        source_delta = torch.zeros_like(y_base)
        misleading_model_delta = torch.full_like(y_base, 100.0)
        key, value, _ = memory.distill_candidate(
            query,
            y_base,
            y_gt,
            source_delta,
            candidate_delta=misleading_model_delta,
        )
        expected_key = torch.nn.functional.normalize(
            query.mean(dim=0), p=2, dim=-1
        )
        expected_value = (y_gt - y_base).mean(dim=0).permute(1, 0)
        self.assertTrue(torch.allclose(key, expected_key))
        self.assertTrue(torch.equal(value, expected_value))
        self.assertEqual(
            memory.last_distill_metadata["initializer"],
            "mean_query_mean_ground_truth_base_delta",
        )

    def test_unified_prediction_uses_one_source_online_softmax(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(adapter, distill_mode="mean")
        query = torch.tensor([[[1.0, 0.0]]])
        online_keys = torch.tensor([[[1.0, 0.0]]])
        online_values = torch.tensor([[[2.0, 4.0]]])
        y_base = torch.zeros(1, 2, 1)
        prediction = memory._prediction_from_online_bank(
            query,
            y_base,
            torch.zeros_like(y_base),
            online_keys,
            online_values,
        )
        combined_keys = torch.cat([adapter.static_keys, online_keys], dim=1)
        combined_values = torch.cat(
            [adapter.static_values, online_values], dim=1
        )
        expected = y_base + adapter.retrieve_from_query(
            query, combined_keys, combined_values
        )
        self.assertTrue(torch.allclose(prediction, expected))
        source_plus_separate_online = (
            y_base
            + adapter.retrieve_from_query(
                query, adapter.static_keys, adapter.static_values
            )
            + adapter.retrieve_from_query(query, online_keys, online_values)
        )
        self.assertFalse(torch.allclose(prediction, source_plus_separate_online))

    def test_unified_mean_value_uses_full_base_residual(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(adapter, distill_mode="mean")
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.tensor([[[2.0], [4.0]]])
        source_delta = torch.tensor([[[0.5], [1.5]]])
        y_gt = torch.tensor([[[5.0], [9.0]]])
        _, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        self.assertTrue(torch.equal(value, torch.tensor([[3.0, 5.0]])))

    def test_optimized_initialization_and_training_reduce_batch_mse(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized",
            prototype_opt_steps=10,
            prototype_opt_lr=0.05,
            historical_replay_only=True,
        )
        query = torch.tensor(
            [[[1.0, 0.0]], [[0.0, 1.0]], [[-1.0, 0.0]]]
        )
        y_base = torch.zeros(3, 2, 1)
        y_gt = torch.tensor(
            [[[1.0], [1.0]], [[2.0], [3.0]], [[-1.0], [-2.0]]]
        )
        source_delta = torch.zeros_like(y_gt)
        residual = y_gt - y_base
        brute_force_losses = []
        for index in range(query.shape[0]):
            brute_force_losses.append(
                float(
                    memory._candidate_training_loss(
                        query,
                        y_base,
                        y_gt,
                        source_delta,
                        query[index],
                        residual[index].permute(1, 0),
                    ).item()
                )
            )
        key, value, _ = memory.distill_candidate(
            query, y_base, y_gt, source_delta
        )
        metadata = memory.last_distill_metadata
        self.assertEqual(
            metadata["initial_sample_index"],
            int(torch.tensor(brute_force_losses).argmin().item()),
        )
        self.assertLessEqual(
            metadata["optimization_final_mse"],
            metadata["optimization_initial_mse"],
        )
        self.assertEqual(tuple(key.shape), (1, 2))
        self.assertEqual(tuple(value.shape), (1, 2))
        self.assertTrue(torch.allclose(key.norm(dim=-1), torch.ones(1)))

    def test_historical_only_admission_never_validates_on_training_batch(self):
        adapter = self.make_adapter()
        memory = TPAOnlineMemory(
            adapter,
            distill_mode="optimized",
            prototype_opt_steps=10,
            prototype_opt_lr=0.05,
            historical_replay_only=True,
            replacement_enabled=False,
        )
        query = torch.tensor([[[1.0, 0.0]]])
        y_base = torch.zeros(1, 2, 1)
        y_gt = torch.ones(1, 2, 1)
        source_delta = torch.zeros_like(y_gt)
        first = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertFalse(first["accepted"])
        self.assertEqual(first["replay_size"], 0)
        self.assertEqual(adapter.online_count, 0)
        second = memory.process_delayed_batch(
            query, y_base, y_gt, source_delta
        )
        self.assertEqual(second["replay_size"], 1)
        self.assertTrue(second["accepted"])
        self.assertEqual(adapter.online_count, 1)
        self.assertEqual(second["prototype_opt_steps"], 10)

class SequentialSplitDatasetTest(unittest.TestCase):
    def test_preserves_split_order_and_lengths(self):
        dataset = SequentialSplitDataset(
            [
                TinyForecastDataset([0, 1]),
                TinyForecastDataset([2]),
                TinyForecastDataset([3, 4]),
            ],
            ["train", "val", "test"],
        )
        self.assertEqual(len(dataset), 5)
        self.assertEqual(
            dataset.split_lengths,
            {"train": 2, "val": 1, "test": 2},
        )
        self.assertEqual(
            [dataset[index] for index in range(len(dataset))],
            [0, 1, 2, 3, 4],
        )
        self.assertEqual(len(dataset.test), 7)


if __name__ == "__main__":
    unittest.main()
