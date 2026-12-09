"""Soft Mesh deployment keeps physical edges and rewards component-ratio gains."""
import unittest
from unittest.mock import Mock
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
import config
import config_radio as radio
from method.Cal_SNR import build_ap_mesh, calculate_noise_dbm
from training_method.Deployment import evaluate_deployment
from training_method.Experiment import validate_model_snapshot
from training_method.Mesh_constraint import MeshPlacementConstraint, connectivity_reward_mode
from training_method.Network_policy import placement_mask, masked_log_probabilities
from training_method.Network_reward import calculate_reward
from training_method.Sinr_loss import validation_objective


class SoftMeshTests(unittest.TestCase):
    def setUp(self):
        self.cfg = radio.channel_config()
        self.settings = config.snapshot()

    def graph(self, count, edges=()):
        cutoff = calculate_noise_dbm(self.cfg) + self.cfg.mesh_snr_threshold_db
        signals = np.full((count, 1, count), cutoff - 1., dtype=float)
        for a, b in edges:
            signals[a, 0, b] = signals[b, 0, a] = cutoff
        return build_ap_mesh([(x, 0) for x in range(count)], list(signals), self.cfg)

    def reward(self, current, previous, joined=False):
        return calculate_reward(0., 0., [], joined, [], self.settings,
            mesh_connectivity=current, prev_mesh_connectivity=previous)

    def test_current_settings_and_radio_thresholds(self):
        self.assertFalse(self.settings['REQUIRE_MESH_CONNECTIVITY'])
        self.assertEqual([self.settings[key] for key in ('COVERAGE_REWARD_WEIGHT',
            'THROUGHPUT_REWARD_WEIGHT', 'CONNECTIVITY_REWARD_WEIGHT',
            'LOAD_BALANCE_REWARD_WEIGHT')], [.2, .5, .1, .2])
        self.assertEqual(self.cfg.mesh_snr_threshold_db, radio.MESH_SNR_THRESHOLD_DB)
        self.assertEqual(self.cfg.client_sinr_threshold_db, radio.CLIENT_SINR_THRESHOLD_DB)
        self.assertEqual(self.cfg.mesh_link_metric, 'SNR')
        self.assertEqual(connectivity_reward_mode(self.settings), 'largest_component_ratio_gain')

    def test_soft_mask_keeps_walls_forbidden_clients_and_existing_aps(self):
        walls = np.array([[0, 1, 0, 0, 0, 0]])
        forbidden = np.array([[0, 0, 1, 0, 0, 0]])
        occupied = [(0, 0), (3, 0)]  # AP and client
        constraint = MeshPlacementConstraint(self.settings, self.cfg, walls.shape)
        simulator = Mock()
        # Recording an isolated AP needs no reverse-map calculation or join.
        constraint.record_ap((0, 0), np.full(walls.shape, -200.),
            self.graph(2), simulator)
        base = placement_mask(walls, forbidden, occupied)
        mask = constraint.apply(base)
        np.testing.assert_array_equal(mask, [[False, False, False, False, True, True]])
        simulator.calculate_reverse_signal_map.assert_not_called()
        logits = tf.constant([[[[1000.], [999.], [998.], [997.], [1.], [2.]]]])
        values = masked_log_probabilities(logits, mask[None]).numpy().ravel()
        self.assertTrue(np.isneginf(values[:4]).all())
        self.assertEqual(np.argmax(values), 5)

    def test_edges_still_require_both_directions_at_original_threshold(self):
        cutoff = calculate_noise_dbm(self.cfg) + self.cfg.mesh_snr_threshold_db
        for forward, reverse, expected in ((cutoff, cutoff, 1),
                (cutoff + 10., cutoff - .001, 0), (cutoff - .001, cutoff + 10., 0),
                (cutoff - 1., cutoff - 1., 0), (np.nan, cutoff + 10., 0)):
            with self.subTest(forward=forward, reverse=reverse):
                maps = [np.array([[-40., forward]]), np.array([[reverse, -40.]])]
                mesh = build_ap_mesh([(0, 0), (1, 0)], maps, self.cfg)
                self.assertEqual(len(mesh['mesh_edges']), expected)
                self.assertEqual(mesh['mesh_connectivity'], 1. if expected else .5)

    def test_zero_ap_single_ap_isolation_bridge_and_largest_group_switch(self):
        cases = [(0, [], 0.), (1, [], 1.), (2, [], .5),
                 (3, [(0, 1)], 2/3), (3, [(0, 1), (1, 2)], 1.),
                 (5, [(0, 1), (2, 3), (3, 4)], 3/5)]
        for count, edges, expected in cases:
            with self.subTest(count=count, edges=edges):
                self.assertEqual(self.graph(count, edges)['mesh_connectivity'], expected)
        switched = self.graph(5, [(0, 1), (2, 3), (3, 4)])
        self.assertEqual(switched['in_mesh'], [False, False, True, True, True])
        empty = self.graph(0)
        self.assertEqual(empty['mesh_components'], [])
        reward, _ = self.reward(0., 0.)
        self.assertEqual(reward, 0.)

    def test_signed_ratio_gains_telescope_to_final_objective(self):
        ratios = [0., 1., .5, 2/3, 1., .8]
        rewards = [self.reward(current, previous)[0]
                   for previous, current in zip(ratios, ratios[1:])]
        self.assertAlmostEqual(rewards[0], .1)
        self.assertAlmostEqual(rewards[1], -.05)
        self.assertAlmostEqual(rewards[2], .1*(2/3-.5))
        self.assertGreater(rewards[3], 0.)
        self.assertLess(rewards[4], 0.)
        metrics = dict(coverage=0., mean_satisfaction=0., load_balance=0.,
                       mesh_connectivity=ratios[-1])
        self.assertAlmostEqual(sum(rewards), validation_objective(metrics, self.settings))
        self.assertAlmostEqual(sum(rewards), .08)
        # A join indicator cannot override the component-ratio objective.
        a, parts = self.reward(.6, .5, joined=False)
        b, _ = self.reward(.6, .5, joined=True)
        self.assertEqual(a, b)
        self.assertAlmostEqual(parts['mesh_connectivity_gain'], .1)
        self.assertAlmostEqual(parts['connectivity_reward'], .01)

    def test_four_weighted_terms_match_final_evaluation(self):
        before = [dict(ap=-1, demand_mbps=100., satisfaction_ratio=0.)]
        after = [dict(ap=0, demand_mbps=100., satisfaction_ratio=.6, access_capacity_mbps=200.)]
        reward, _ = calculate_reward(.8, 0., after, False, before, self.settings,
            mesh_connectivity=2/3, prev_mesh_connectivity=0.)
        metrics = dict(coverage=.8, mean_satisfaction=.6, load_balance=1., mesh_connectivity=2/3)
        self.assertAlmostEqual(reward, .2*.8 + .5*.6 + .1*(2/3) + .2)
        self.assertAlmostEqual(reward, validation_objective(metrics, self.settings))

    def test_new_objective_rejects_missing_or_invalid_ratios(self):
        for values in ({}, dict(mesh_connectivity=1.),
                dict(mesh_connectivity=np.nan, prev_mesh_connectivity=0.),
                dict(mesh_connectivity=1., prev_mesh_connectivity=-.1)):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, 'connectivity ratios'):
                calculate_reward(0., 0., [], True, [], self.settings, **values)

    def test_greedy_random_and_zero_ap_deployment_use_shared_soft_mask(self):
        class Propagation:
            def calculate_signal_map(self, position):
                signal = (-40. - 25. * np.abs(np.arange(9) - position[0]))[None]
                return signal, float(signal.mean())
        simulator = Propagation()  # Deliberately has no reverse-map method.
        walls, forbidden = np.zeros((1, 9)), np.zeros((1, 9))
        walls[0, 2] = 1
        forbidden[0, 3] = 1
        choices = iter([0, 7, 6])
        def policy(inputs, training=False):
            logits = np.zeros((1, 1, 9, 1), np.float32)
            logits[0, 0, [2, 3, 8], 0] = 1000.  # Invalid wall/forbidden/client.
            logits[0, 0, next(choices), 0] = 100.
            return tf.constant(logits), tf.constant([[0.]])
        def deploy(count=3, **kwargs):
            return evaluate_deployment(walls, forbidden, [(8, 0)], [100.], count,
                simulator, self.cfg, radio.snapshot(), 8, feature_settings=self.settings, **kwargs)
        greedy = deploy(policy=policy)
        self.assertEqual(greedy['ap_positions'], [[0, 0], [7, 0], [6, 0]])
        self.assertEqual(greedy['in_mesh'], [False, True, True])
        self.assertEqual(greedy['metrics']['mesh_connectivity'], 2/3)
        self.assertEqual([(e['ap_a'], e['ap_b']) for e in greedy['mesh_edges']], [(1, 2)])
        for seed in range(3):
            random = deploy(rng=np.random.default_rng(seed))
            positions = random['ap_positions']
            self.assertEqual(len(set(map(tuple, positions))), 3)
            self.assertTrue(all(x not in (2, 3, 8) for x, _ in positions))
        empty = deploy(0, rng=np.random.default_rng(0))
        self.assertEqual(empty['metrics']['mesh_connectivity'], 0.)
        self.assertEqual(empty['mesh_edges'], [])

    def test_latest_selection_rejects_legacy_join_objective_but_allows_explicit_replay(self):
        saved = dict(environment_version=config.ENVIRONMENT_VERSION, radio=radio.snapshot(),
            model_module=config.MODEL_MODULE, model_architecture=config.MODEL_ARCHITECTURE,
            training=dict(self.settings, REWARD_OBJECTIVE_VERSION='legacy_final_objective'))
        with self.assertRaisesRegex(ValueError, 'reward objective'):
            validate_model_snapshot(saved)
        validate_model_snapshot(saved, require_selected=False)


if __name__ == '__main__':
    unittest.main()
