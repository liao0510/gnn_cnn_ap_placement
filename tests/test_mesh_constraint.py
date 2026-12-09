"""Hard two-way Mesh feasibility, shared deployment, and snapshot semantics."""
import importlib
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
import config
import config_radio as radio
from config_radio import ChannelConfig
from method.Cal_SNR import calculate_noise_dbm, build_ap_mesh
from training_method.Mesh_constraint import MeshPlacementConstraint, requires_mesh
from training_method.Network_policy import placement_mask, masked_log_probabilities
from training_method.Network_reward import calculate_reward
from training_method.Sinr_loss import validation_objective
from training_method.Deployment import evaluate_deployment
from training_method.Experiment import validate_model_snapshot
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state


class GridPropagation:
    """Adjacent cells connect; two cells apart cannot connect at 4 or 13 dB."""
    def calculate_signal_map(self, position):
        x, _ = position
        signal = (-40. - 25. * np.abs(np.arange(9) - x))[None, :]
        return signal, float(signal.mean())

    calculate_reverse_signal_map = calculate_signal_map


class MeshConstraintTests(unittest.TestCase):
    def test_first_seed_then_bidirectional_threshold_with_obstacles_and_occupied(self):
        for threshold in (4., 13.):
            cfg = ChannelConfig(mesh_snr_threshold_db=threshold)
            cutoff = calculate_noise_dbm(cfg) + threshold
            forward = np.array([[-40., cutoff, cutoff + 1., cutoff - .001, np.nan, -40.]])
            reverse = np.array([[-40., cutoff, cutoff - .001, cutoff + 1., -40., -40.]])
            constraint = MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY': True}, cfg, forward.shape)
            walls = np.zeros_like(forward)
            forbidden = np.zeros_like(forward); forbidden[0, 5] = 1
            base = placement_mask(walls, forbidden)
            np.testing.assert_array_equal(constraint.apply(base), base)
            simulator = SimpleNamespace(calculate_reverse_signal_map=lambda p: (reverse, 0.))
            constraint.record_ap((0, 0), forward, {'mesh_connected': True, 'in_mesh': [True]}, simulator)
            mask = constraint.apply(placement_mask(walls, forbidden, [(0, 0)]))
            np.testing.assert_array_equal(mask, [[False, True, False, False, False, False]])
            # The threshold is inclusive and each candidate agrees with actual edges.
            for x in range(1, 5):
                new_map = np.full_like(forward, -40.); new_map[0, 0] = reverse[0, x]
                net = build_ap_mesh([(0, 0), (x, 0)],
                    [np.clip(forward, -100., -20.), np.clip(new_map, -100., -20.)], cfg)
                self.assertEqual(bool(mask[0, x]), net['mesh_connected'])

    def test_connected_chain_joins_any_previous_ap_without_requiring_a_clique(self):
        cfg = ChannelConfig(mesh_snr_threshold_db=13.)
        simulator = GridPropagation()
        constraint = MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY': True}, cfg, (1, 9))
        aps, maps = [], []
        for x in range(5):
            available = constraint.apply(placement_mask(np.zeros((1, 9)), np.zeros((1, 9)), aps))
            self.assertTrue(available[0, x])
            if x:
                self.assertFalse(available[0, min(x + 1, 8)])
            aps.append((x, 0)); maps.append(simulator.calculate_signal_map((x, 0))[0])
            net = build_ap_mesh(aps, [np.clip(m, -100., -20.) for m in maps], cfg)
            constraint.record_ap((x, 0), maps[-1], net, simulator, prepare_next=x < 4)
            self.assertTrue(net['mesh_connected'])
        self.assertEqual(len(net['mesh_edges']), 4)  # A chain, no all-to-all requirement.

    def test_no_feasible_cell_and_actual_disconnection_fail_without_relaxation(self):
        cfg = ChannelConfig()
        c = MeshPlacementConstraint({'REQUIRE_MESH_CONNECTIVITY': True}, cfg, (1, 2))
        signal = np.array([[-40., -200.]])
        sim = SimpleNamespace(calculate_reverse_signal_map=lambda p: (signal, 0.))
        c.record_ap((0, 0), signal, {'mesh_connected': True, 'in_mesh': [True]}, sim)
        with self.assertRaisesRegex(ValueError, 'No mesh-connected'):
            c.apply(np.array([[False, True]]))
        with self.assertRaisesRegex(ValueError, 'Selected AP violates'):
            c.record_ap((1, 0), signal, {'mesh_connected': False, 'in_mesh': [True, False]}, sim)
        c.reachable[0, 1] = True
        with self.assertRaisesRegex(ValueError, 'Actual AP-AP'):
            c.record_ap((1, 0), signal, {'mesh_connected': False, 'in_mesh': [True, False]}, sim)

    def test_saved_hard_mask_is_used_by_ppo_log_probabilities(self):
        mask = np.array([[[False, True, False]]])
        logits = tf.constant([[[[1000.], [0.], [999.]]]])
        values = masked_log_probabilities(logits, mask).numpy().ravel()
        self.assertEqual(values[1], 0.)
        self.assertTrue(np.isneginf(values[[0, 2]]).all())

    def test_hard_constraint_removes_conn_from_step_and_final_objective(self):
        settings = dict(config.reward_settings(), REQUIRE_MESH_CONNECTIVITY=True,
                        CONNECTIVITY_REWARD_WEIGHT=.9)
        true_reward, true_parts = calculate_reward(.5, .5, [], True, [], settings)
        false_reward, false_parts = calculate_reward(.5, .5, [], False, [], settings)
        self.assertEqual(true_reward, 0.)
        self.assertEqual(false_reward, 0.)
        self.assertEqual(true_parts['connectivity'], 1.)  # Diagnostic remains intact.
        self.assertEqual(false_parts['connectivity'], 0.)
        metrics = dict(coverage=.8, mean_satisfaction=.6, load_balance=.7, sinr_loss_sum=.4)
        # No connectivity metric is even needed to evaluate the new objective.
        self.assertAlmostEqual(validation_objective(metrics, settings), .2*.8+.5*.6+.2*.7)

    def test_legacy_snapshot_keeps_soft_behavior_and_original_bonus(self):
        settings = dict(config.reward_settings(), CONNECTIVITY_REWARD_WEIGHT=.1)
        settings.pop('REQUIRE_MESH_CONNECTIVITY')
        settings.pop('REWARD_OBJECTIVE_VERSION')
        self.assertFalse(requires_mesh(settings))
        c = MeshPlacementConstraint(settings, ChannelConfig(), (1, 2))
        mask = np.array([[False, True]])
        np.testing.assert_array_equal(c.apply(mask), mask)
        reward, _ = calculate_reward(.5, .5, [], True, [], settings)
        self.assertAlmostEqual(reward, .1)
        snapshot = dict(environment_version=config.ENVIRONMENT_VERSION,
            model_module=config.MODEL_MODULE, model_architecture=config.MODEL_ARCHITECTURE,
            training=dict(config.snapshot(), REQUIRE_MESH_CONNECTIVITY=True), radio=radio.snapshot())
        with self.assertRaisesRegex(ValueError, 'Mesh placement constraint'):
            validate_model_snapshot(snapshot)
        validate_model_snapshot(snapshot, require_selected=False)

    def test_constraint_and_objective_change_leave_all_state_tensors_identical(self):
        cfg = ChannelConfig()
        walls = np.zeros((4, 5))
        aps, clients, demands = [(0, 0), (1, 0)], [(3, 2)], [100.]
        maps = [np.full(walls.shape, -40.), np.full(walls.shape, -45.)]
        net = run_network_environment(aps, clients, demands, maps, cfg)
        settings = dict(config.snapshot(), MAX_NODES=8)
        legacy = dict(settings, REQUIRE_MESH_CONNECTIVITY=True, CONNECTIVITY_REWARD_WEIGHT=0.,
                      REWARD_OBJECTIVE_VERSION='hard_mesh_coverage_throughput_load_sinr_loss_v3')
        def state(values):
            return build_state(walls, walls, aps, clients, demands, maps[0], net, 2, 5, 8,
                feature_settings=values, grid_size_meters=.1, channel_cfg=cfg, mac_efficiency=.7)
        before, after = state(legacy), state(settings)
        for key in ('map', 'nodes', 'adjacency', 'mask'):
            np.testing.assert_array_equal(before[key], after[key])

    def test_greedy_and_random_baseline_obey_same_hard_constraint(self):
        cfg = ChannelConfig(mesh_snr_threshold_db=13.)
        shape = (1, 9)
        settings = dict(config.snapshot(), MAX_NODES=8, REQUIRE_MESH_CONNECTIVITY=True)
        physical = dict(MAC_EFFICIENCY=.7, GRID_SIZE_METERS=.1, COVERAGE_THRESHOLD_DBM=-60.)
        calls = []

        def policy(inputs, training=False):
            logits = np.arange(9, dtype=np.float32).reshape(1, 1, 9, 1)
            if not calls:
                logits[0, 0, 0, 0] = 100.
            calls.append(1)
            return tf.constant(logits), tf.constant([[0.]])

        greedy = evaluate_deployment(np.zeros(shape), np.zeros(shape), [(8, 0)], [100.],
            5, GridPropagation(), cfg, physical, 8, policy=policy, feature_settings=settings)
        self.assertEqual(greedy['ap_positions'], [[x, 0] for x in range(5)])
        for seed in range(3):
            random = evaluate_deployment(np.zeros(shape), np.zeros(shape), [(8, 0)], [100.],
                5, GridPropagation(), cfg, physical, 8, rng=np.random.default_rng(seed), feature_settings=settings)
            self.assertEqual(random['metrics']['mesh_connectivity'], 1.)
            self.assertEqual(random['metrics']['mesh_connected'], 1.)

    def test_reverse_channel_map_matches_exhaustive_candidate_transmission(self):
        # Run the production ray integrator on NumPy, no CUDA allocation needed.
        module = importlib.import_module('method.Cal_average_gpu')
        walls = np.zeros((5, 7)); walls[1:4, 3] = [1, 6, 10]
        with patch.object(module, 'cp', np):
            sim = module.Cal_db_gpu(walls=walls, row_chunk=2)
            receiver = (0, 2)
            reverse = sim.calculate_reverse_signal_map(receiver)[0]
            for y, x in zip(*np.where(walls == 0)):
                actual = sim.calculate_signal_map((int(x), int(y)))[0][receiver[1], receiver[0]]
                self.assertEqual(reverse[y, x], actual)


if __name__ == '__main__':
    unittest.main()
