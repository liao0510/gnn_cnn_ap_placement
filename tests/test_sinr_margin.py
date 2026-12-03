"""Headroom incentives, physical interference attribution and v4/v5 model paths."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import config
from config_radio import ChannelConfig
from networks.factory import build_network
from networks.catalog import model_spec
from networks.common.ap_geometry import APGeometryContext
from networks.gnn_cnn_bidirectional.layers import NodeRelations
from training_method.AP_context_features import *
from training_method.Sinr_margin import margin_rows, sinr_margin_score
from training_method.Network_environment import run_network_environment
from training_method.Network_reward import calculate_reward
from training_method.Network_state import build_state
from training_method.State_schema import state_spec
from training_method.Prediction_analysis import final_metrics


def allocation(sinr=23., tones=484, ap=0, demand=100., duty=1.):
    return dict(ap=ap, demand_mbps=demand, ru_tones=tones, time_fraction=duty,
                sinr_db=sinr, satisfaction_ratio=1.)


def fixture(module='networks.gnn_cnn_multiscale.network', aps=((1, 1), (8, 1))):
    walls = np.zeros((9, 13))
    clients = [(2, 5), (11, 7)]
    signals = [np.full(walls.shape, -50.) for _ in aps]
    for i, signal in enumerate(signals):
        signal[5, 2] = -40. if i == 0 else -75.
        signal[7, 11] = -75. if i == 0 else -40.
    cfg = ChannelConfig()
    network = run_network_environment(aps, clients, [100., 100.], signals, cfg, mac_efficiency=.7)
    with patch.multiple(config, MODEL_MODULE=module, MAX_NODES=8, STATE_FEATURE_VERSION=MARGIN_STATE_VERSION):
        settings = config.snapshot()
    state = build_state(walls, walls, aps, clients, [100., 100.], np.full(walls.shape, -50.),
                        network, len(aps), 5, 8, feature_settings=settings,
                        grid_size_meters=.1, channel_cfg=cfg, mac_efficiency=.7)
    return state, network, settings, cfg


def make_model(settings):
    return build_network(snapshot=dict(training=settings, state_features=state_spec(settings),
        model_module=settings['MODEL_MODULE'], model_architecture=model_spec(settings['MODEL_MODULE'], settings['STATE_FEATURE_VERSION'])['architecture']))


class MarginScoreTests(unittest.TestCase):
    def test_threshold_headroom_saturation_deficit_and_all_client_denominator(self):
        cfg = ChannelConfig()
        values = margin_rows([allocation(sinr=v) for v in (13., 20., 23., 24.5, 26., 40.)], cfg, .7)
        np.testing.assert_allclose([r['sinr_margin_score'] for r in values], [.6, .74, .8, .9, 1., 1.])
        rows = [allocation(26.), allocation(ap=-1), allocation(60., tones=106), allocation(demand=0.)]
        self.assertAlmostEqual(sinr_margin_score(rows, cfg, .7), 1/3)
        self.assertEqual(sinr_margin_score([], cfg), 0.)
        self.assertEqual(sinr_margin_score([allocation(demand=0.)], cfg), 0.)

    def test_actual_ru_time_and_efficiency_and_unclipped_sinr_set_requirement(self):
        cfg = ChannelConfig()
        self.assertEqual(margin_rows([allocation()], cfg, .7)[0]['required_sinr_db'], 23.)
        self.assertEqual(margin_rows([allocation(duty=.5)], cfg, .7)[0]['required_sinr_db'], 37.)
        self.assertEqual(margin_rows([allocation()], cfg, .35)[0]['required_sinr_db'], 37.)
        row = margin_rows([allocation(65., tones=242)], cfg, .7)[0]
        self.assertEqual(row['sinr_margin_db'], 28.)
        self.assertEqual(row['sinr_margin_score'], 1.)
        row = margin_rows([allocation(65., tones=106)], cfg, .7)[0]
        self.assertFalse(row['resource_feasible'])
        self.assertIsNone(row['sinr_margin_db'])

    def test_margin_delta_penalizes_lost_headroom_without_repeating_bonus(self):
        settings = dict(config.reward_settings(), COVERAGE_REWARD_WEIGHT=0., THROUGHPUT_REWARD_WEIGHT=0.,
                        CONNECTIVITY_REWARD_WEIGHT=0., LOAD_BALANCE_REWARD_WEIGHT=0.,
                        SINR_MARGIN_REWARD_WEIGHT=.1, SINR_LOSS_REWARD_WEIGHT=0.)
        full, borderline = [allocation(26.)], [allocation(23.)]
        value, parts = calculate_reward(.5, .5, borderline, False, full, settings, mac_efficiency=.7)
        self.assertAlmostEqual(value, -.02)
        self.assertAlmostEqual(parts['sinr_margin'], -.2)
        same, _ = calculate_reward(.5, .5, full, False, full, settings, mac_efficiency=.7)
        self.assertEqual(same, 0.)
        states = [[], borderline, full, borderline]
        total = sum(calculate_reward(.5, .5, b, False, a, settings, mac_efficiency=.7)[0]
                    for a, b in zip(states, states[1:]))
        self.assertAlmostEqual(total, .1*.8)

    def test_old_snapshot_does_not_inherit_fifth_objective_and_parameters_are_validated(self):
        old = dict(COVERAGE_REWARD_WEIGHT=.2, THROUGHPUT_REWARD_WEIGHT=.55, CONNECTIVITY_REWARD_WEIGHT=.1,
                   LOAD_BALANCE_REWARD_WEIGHT=.15, COVERAGE_GAIN_SCALE=1., THROUGHPUT_GAIN_SCALE=1.)
        self.assertEqual(config.reward_settings(old)['SINR_MARGIN_REWARD_WEIGHT'], 0.)
        for settings in ({'SINR_MARGIN_TARGET_DB': 0.}, {'SINR_MARGIN_DEFICIT_SCALE_DB': float('nan')},
                         {'SINR_MARGIN_AT_TARGET_SCORE': 1.}):
            with self.assertRaises(ValueError):
                sinr_margin_score([], settings=settings)


class ContextTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_interference_loss_matches_removing_only_interferer_and_idle_AP_harms_clients(self):
        cfg = ChannelConfig()
        aps, clients = [(0, 0), (1, 0)], [(4, 1)]
        signals = [np.full((3, 5), -40.), np.full((3, 5), -60.)]
        network = run_network_environment(aps, clients, [100.], signals, cfg)
        self.assertEqual(network['connected_AP'], [0])
        harm = ap_interference_harm(network, 2, cfg)
        alone = run_network_environment(aps[:1], clients, [100.], signals[:1], cfg)
        expected = alone['allocation_results'][0]['sinr_db'] - network['allocation_results'][0]['sinr_db']
        self.assertAlmostEqual(harm[1]['mean_loss_db'], expected)
        self.assertGreater(harm[1]['max_loss_db'], 20.)
        self.assertEqual(harm[0]['mean_loss_db'], 0.)

    def test_new_features_retain_core_physics_and_correct_meter_geometry(self):
        state, network, settings, cfg = fixture()
        original = copy.deepcopy(network)
        old_settings = dict(settings, STATE_FEATURE_VERSION='sinr_gap_v2')
        walls = np.zeros((9, 13))
        old = build_state(walls, walls, [(1, 1), (8, 1)], [(2, 5), (11, 7)], [100., 100.],
                          np.full(walls.shape, -50.), network, 2, 5, 8, feature_settings=old_settings,
                          channel_cfg=cfg, mac_efficiency=.7)
        for key in ('map', 'adjacency', 'mask'):
            np.testing.assert_array_equal(old[key], state[key])
        np.testing.assert_array_equal(old['nodes'], state['nodes'][:, :21])
        self.assertAlmostEqual(state['nodes'][0, AP_CLIENT_COUNT], .1)
        self.assertAlmostEqual(state['nodes'][0, AP_NEAREST_DISTANCE], .7/20.)
        self.assertEqual(state['nodes'][0, AP_NEIGHBOR_KNOWN], 1.)
        np.testing.assert_allclose(state['nodes'][0, PHYSICAL_XY], [.1/20, .1/20])
        row = margin_rows(network['allocation_results'], cfg, .7)[0]
        self.assertAlmostEqual(state['nodes'][2, CLIENT_SIGNED_MARGIN], row['sinr_margin_db']/40., places=6)
        np.testing.assert_array_equal(state['nodes'][4:], 0.)
        for key in ('allocation_results', 'client_links', 'network_summary'):
            self.assertEqual(network[key], original[key])
        np.testing.assert_array_equal(network['mesh_adjacency'], original['mesh_adjacency'])

    def test_first_AP_neighbor_and_empty_service_flags_are_not_fake_zero_distances(self):
        state, _, _, _ = fixture(aps=((1, 1),))
        self.assertEqual(state['nodes'][0, AP_NEIGHBOR_KNOWN], 0.)
        self.assertEqual(state['nodes'][0, AP_NEAREST_DISTANCE], 0.)
        empty, _, _, _ = fixture(aps=())
        self.assertTrue(all(np.all(np.isfinite(v)) for v in empty.values()))
        np.testing.assert_array_equal(empty['nodes'][:2, CLIENT_REQUIRED_SINR:CLIENT_MARGIN_KNOWN+1], 0.)

    def test_pair_encoder_is_permutation_equivariant_and_masks_padding(self):
        state, _, _, _ = fixture()
        nodes, mask = state['nodes'][None], state['mask'][None]
        layer = APGeometryContext()
        expected = layer([nodes, mask]).numpy()
        perm = [3, 1, 5, 0, 2, 4, 7, 6]
        np.testing.assert_allclose(layer([nodes[:, perm], mask[:, perm]]), expected[:, perm], atol=1e-6)
        padded = nodes.copy(); padded[:, 4:] = 100.
        np.testing.assert_allclose(layer([padded, mask]), expected, atol=1e-6)

    def test_new_load_harm_distance_and_client_margin_inputs_reach_actor_critic(self):
        tf.random.set_seed(71)
        state, _, settings, _ = fixture()
        model = make_model(settings)
        nodes = tf.Variable(state['nodes'][None])
        with tf.GradientTape() as tape:
            actor, value = model([state['map'][None], nodes, state['adjacency'][None], state['mask'][None]])
            loss = tf.math.log(actor[0, 4, 5, 0]) + value[0, 0]
        gradient = tape.gradient(loss, nodes).numpy()
        self.assertTrue(np.all(np.isfinite(gradient)))
        for part in (gradient[0, :2, 21:29], gradient[0, 2:4, 29:32], gradient[0, :2, 33:35]):
            self.assertGreater(np.max(np.abs(part)), 1e-10)

    def test_zero_demand_count_is_distinct_from_load_objective_count(self):
        walls = np.zeros((9, 13)); cfg = ChannelConfig()
        aps, clients, demands = [(1, 1)], [(2, 5), (11, 7)], [100., 0.]
        signal = np.full(walls.shape, -40.)
        network = run_network_environment(aps, clients, demands, [signal], cfg, mac_efficiency=.7)
        state = build_state(walls, walls, aps, clients, demands, signal, network, 1, 5, 8,
                            channel_cfg=cfg, mac_efficiency=.7)
        self.assertAlmostEqual(state['nodes'][0, AP_CLIENT_COUNT], .2)
        self.assertAlmostEqual(state['nodes'][0, AP_POSITIVE_CLIENT_COUNT], .1)
        self.assertEqual(state['nodes'][2, CLIENT_MARGIN_KNOWN], 0.)

    def test_all_selected_models_accept_features_and_new_models_save_load(self):
        modules = list(config.TRAIN_MODEL_MODULES)
        for module in modules:
            tf.keras.backend.clear_session()
            state, network, settings, cfg = fixture(module)
            model = make_model(settings)
            x = [state[k][None] for k in ('map', 'nodes', 'adjacency', 'mask')]
            with tf.GradientTape() as tape:
                actor, critic = model(x, training=True)
                loss = -tf.math.log(actor[0, 4, 5, 0]) + critic[0, 0]**2
            gradients = tape.gradient(loss, model.trainable_variables)
            self.assertTrue(all(g is None or np.all(np.isfinite(g)) for g in gradients), module)
            self.assertAlmostEqual(float(tf.reduce_sum(actor)), 1., places=5)
            self.assertTrue(np.all(np.isfinite(critic)))
            if module.endswith('gnn_cnn_multiscale.network') or module.endswith('gnn_cnn_bidirectional.network'):
                expected = model(x, training=False)
                with tempfile.TemporaryDirectory() as folder:
                    path = str(Path(folder)/'model.keras'); model.save(path)
                    restored = tf.keras.models.load_model(path, compile=False)
                    for a, b in zip(expected, restored(x, training=False)):
                        np.testing.assert_allclose(a, b, atol=1e-6)
            self.assertAlmostEqual(final_metrics(.5, network, cfg=cfg, mac_efficiency=.7,
                settings=settings)['sinr_margin'], sinr_margin_score(network['allocation_results'], cfg, .7, settings))

    def test_bidirectional_v5_all_AP_pairs_even_when_mesh_edge_absent(self):
        state, _, settings, _ = fixture('networks.gnn_cnn_bidirectional.network')
        self.assertEqual(settings['STATE_FEATURE_VERSION'], MARGIN_RELATION_STATE_VERSION)
        self.assertEqual(state['nodes'].shape, (8, 35+8*8))
        adjacency = state['adjacency'].copy(); adjacency[0, 1] = adjacency[1, 0] = 0.
        relations, connected = NodeRelations(8, core_width=35, ap_geometry=True)([
            state['nodes'][None, :, :35], state['nodes'][None], adjacency[None], state['mask'][None]])
        self.assertEqual(connected[0, 0, 1], 1.)
        self.assertAlmostEqual(float(relations[0, 0, 1, 10]), .7/20., places=6)
        self.assertEqual(adjacency[0, 1], 0.)


if __name__ == '__main__':
    unittest.main()
