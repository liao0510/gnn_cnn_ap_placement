"""Receiver-specific interference inputs, pair messages and checkpoint isolation."""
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
from method.Cal_SNR import calculate_noise_dbm
from networks.catalog import model_spec
from networks.factory import build_network
from networks.common.interference import ObservedInterferenceContext
from training_method.Interference_features import *
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.State_schema import state_spec
from training_method.Network_reward import calculate_reward
from training_method.Prediction_analysis import final_metrics

F = {name: i for i, name in enumerate(INTERFERENCE_PAIR_FIELDS)}


def fixture(powers=(-40., -60.), clients=((7, 2), (4, 6)), module=None, slots=8,
            signals=None, demands=None):
    aps = [(i, 0) for i in range(len(powers))]
    walls = np.zeros((9, 11))
    cfg = ChannelConfig()
    demands = [100.] * len(clients) if demands is None else demands
    signals = [np.full(walls.shape, p) for p in powers] if signals is None else signals
    net = run_network_environment(aps, clients, demands, signals, cfg)
    with patch.multiple(config, MAX_NODES=slots, STATE_FEATURE_VERSION=INTERFERENCE_STATE_VERSION,
                        MODEL_MODULE=module or 'networks.gnn_cnn_multiscale.network'):
        settings = config.snapshot()
    state = build_state(walls, walls, aps, clients, demands, np.full(walls.shape, -40.),
                        net, len(aps), 5, slots, feature_settings=settings, channel_cfg=cfg)
    pairs = state['nodes'][:, INTERFERENCE_CORE_FEATURES:].reshape(slots, slots, INTERFERENCE_PAIR_FEATURES)
    return state, pairs, net, settings, (walls, aps, clients, demands, cfg)


def inputs(state):
    return [state[k][None] for k in ('map', 'nodes', 'adjacency', 'mask')]


def model_for(settings):
    spec = model_spec(settings['MODEL_MODULE'], settings['STATE_FEATURE_VERSION'])
    return build_network(snapshot=dict(training=settings, model_module=spec['module'],
        model_architecture=spec['architecture'], state_features=state_spec(settings)))


class InterferenceFeatureTests(unittest.TestCase):
    def test_each_pair_matches_analytic_power_share_and_individual_sinr_loss(self):
        state, pair, net, _, (_, aps, clients, _, cfg) = fixture()
        noise = 10. ** (calculate_noise_dbm(cfg)/10.)
        expected_share = 1e-6/(noise+1e-6)
        expected_loss = 10*np.log10((noise+1e-6)/noise)
        for u in range(len(clients)):
            n = len(aps)+u
            self.assertEqual(pair[0, n, F['serving']], 1.)
            self.assertEqual(pair[0, n, F['reference']], 1.)
            self.assertEqual(pair[0, n, F['interference_share']], 0.)
            self.assertEqual(pair[0, n, F['sinr_loss']], 0.)
            self.assertAlmostEqual(pair[1, n, F['interference_share']], expected_share, places=6)
            self.assertAlmostEqual(pair[1, n, F['sinr_loss']], expected_loss/40, places=6)
            np.testing.assert_array_equal(pair[:, n], pair[n])
        np.testing.assert_array_equal(pair[:2, :2], 0.)
        np.testing.assert_array_equal(pair[2:4, 2:4], 0.)
        np.testing.assert_array_equal(pair[4:], 0.)
        np.testing.assert_array_equal(pair[:, 4:], 0.)
        self.assertEqual(net['ap_resources'][1]['throughput_mbps'], 0.)  # idle AP still interferes

    def test_unserved_clients_keep_all_pairs_and_best_existing_mesh_reference(self):
        state, pair, net, _, (_, aps, _, _, _) = fixture(powers=(-60., -65., -70.))
        self.assertEqual(net['connected_AP'], [-1, -1])
        self.assertEqual(pair[0, 3, F['reference']], 1.)
        np.testing.assert_array_equal(pair[:3, 3, F['serving']], 0.)
        self.assertLess(pair[0, 3, F['candidate_sinr']], (4+40)/80.)
        self.assertGreater(pair[1, 3, F['sinr_loss']], 0.)
        self.assertEqual(state['adjacency'][0, 3], 0.)  # reasoning is not physical association
        self.assertEqual(state['nodes'][3, 19], 0.)  # no invented RU requirement

    def test_outside_mesh_AP_is_an_interferer_not_a_reference(self):
        signals = [np.full((9, 11), -50.) for _ in range(3)]
        signals[0][0, 1:3] = -200.
        signals[1][0, 0] = signals[2][0, 0] = -200.
        for signal, p in zip(signals, [-30., -40., -60.]):
            signal[2, 7] = p
        _, pair, net, _, _ = fixture(powers=(0, 0, 0), clients=((7, 2),), signals=signals)
        self.assertEqual(net['in_mesh'], [False, True, True])
        self.assertEqual(net['connected_AP'], [-1])
        self.assertEqual(pair[0, 3, F['in_mesh']], 0.)
        self.assertEqual(pair[1, 3, F['reference']], 1.)
        self.assertGreater(pair[0, 3, F['sinr_loss']], .2)

    def test_zero_demand_failed_links_and_extreme_powers_are_not_filtered_or_clipped(self):
        _, pair, _, _, _ = fixture(powers=(-20., -130.), demands=[0., 100.])
        self.assertLess(pair[1, 2, F['rssi']], 0.)
        self.assertGreater(pair[0, 2, F['candidate_sinr']], 1.)
        self.assertEqual(pair[1, 2, F['known']], 1.)  # zero-demand client is still present
        self.assertGreater(pair[1, 2, F['interference_share']], 0.)

    def test_adding_AP_rebuilds_all_existing_pairs_and_preserves_core_physics_reward(self):
        before, bpair, _, _, _ = fixture(powers=(-40.,))
        state, pair, net, settings, (walls, aps, clients, demands, cfg) = fixture()
        self.assertLess(pair[0, 2, F['candidate_sinr']], bpair[0, 1, F['candidate_sinr']])
        original = copy.deepcopy(net)
        old = build_state(walls, walls, aps, clients, demands, np.full(walls.shape, -40.), net,
            len(aps), 5, 8, feature_settings=dict(settings, STATE_FEATURE_VERSION='sinr_margin_v4'), channel_cfg=cfg)
        for key in ('map', 'adjacency', 'mask'):
            np.testing.assert_array_equal(old[key], state[key])
        np.testing.assert_array_equal(old['nodes'], state['nodes'][:, :35])
        for key in ('allocation_results', 'client_links', 'network_summary', 'mesh_edges'):
            self.assertEqual(original[key], net[key])
        np.testing.assert_array_equal(original['mesh_adjacency'], net['mesh_adjacency'])
        self.assertEqual(final_metrics(.5, net, cfg=cfg, settings=settings),
                         final_metrics(.5, net, cfg=cfg, settings=dict(settings, STATE_FEATURE_VERSION='sinr_margin_v4')))
        baseline = dict(settings, STATE_FEATURE_VERSION='sinr_margin_v4')
        self.assertEqual(config.reward_settings(settings), config.reward_settings(baseline))
        args = (.5, .4, net['allocation_results'], True, [])
        ratios = dict(mesh_connectivity=net['mesh_connectivity'], prev_mesh_connectivity=0.)
        self.assertEqual(calculate_reward(*args, reward_settings=config.reward_settings(settings), channel_cfg=cfg, **ratios),
                         calculate_reward(*args, reward_settings=config.reward_settings(baseline), channel_cfg=cfg, **ratios))

    def test_version_dimensions_empty_populations_and_historic_layout_detection(self):
        self.assertEqual(state_spec(dict(config.snapshot(), STATE_FEATURE_VERSION=INTERFERENCE_STATE_VERSION))['node_features'], 36+64*10)
        for version, width in (('residual_demand_v1', 15), ('sinr_gap_v2', 21),
                               ('sinr_margin_v4', 35), ('link_relation_v3', 21+64*8),
                               ('link_margin_v5', 35+64*8)):
            self.assertEqual(state_spec(dict(config.snapshot(), STATE_FEATURE_VERSION=version))['node_features'], width)
            self.assertEqual(interference_slots(width), 0)
        for powers, clients in (((), ((7, 2),)), ((-40.,), ())):
            state, pair, _, _, _ = fixture(powers=powers, clients=clients)
            self.assertTrue(all(np.all(np.isfinite(v)) for v in state.values()))
            np.testing.assert_array_equal(pair, 0.)
        bad = dict(config.snapshot(), MAX_NODES=0)
        with self.assertRaises(ValueError): state_spec(bad)


class InterferenceNetworkTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def permute(self, state, perm):
        x = inputs(state)
        pairs = x[1][..., INTERFERENCE_CORE_FEATURES:].reshape(1, 8, 8, 10)
        x[1] = x[1][:, perm].copy()
        x[1][..., INTERFERENCE_CORE_FEATURES:] = pairs[:, perm][:, :, perm].reshape(1, 8, 80)
        x[2] = x[2][:, perm][:, :, perm]
        x[3] = x[3][:, perm]
        return x

    def test_pair_context_is_permutation_equivariant_and_padding_invariant(self):
        state, _, _, _, _ = fixture()
        x = inputs(state)
        layer = ObservedInterferenceContext(slots=8)
        expected = layer([x[1], x[3]])
        perm = [3, 1, 5, 0, 2, 4, 7, 6]
        y = self.permute(state, perm)
        np.testing.assert_allclose(layer([y[1], y[3]]), expected.numpy()[:, perm], atol=1e-6)
        changed = x[1].copy(); changed[:, 4:] = 1000.
        changed[..., 36:].reshape(1, 8, 8, 10)[:, :, 4:] = 1000.
        np.testing.assert_allclose(layer([changed, x[3]]), expected, atol=1e-6)

    def test_each_individual_victim_is_encoded_before_pooling(self):
        tf.random.set_seed(29)
        state, _, _, _, _ = fixture()
        x = inputs(state)
        layer = ObservedInterferenceContext(8)
        # Give the clients different demand/margins; move the SAME two losses
        # between them. Their mean/max loss stays identical, pair context changes.
        x[1][0, 2, 7] = .2; x[1][0, 3, 7] = .8
        x[1][0, 2, 30] = -.1; x[1][0, 3, 30] = .5
        pairs = x[1][..., 36:].reshape(1, 8, 8, 10)
        pairs[0, 1, 2, 9] = pairs[0, 2, 1, 9] = .1
        pairs[0, 1, 3, 9] = pairs[0, 3, 1, 9] = .7
        a = layer([x[1], x[3]])
        y = x[1].copy(); p = y[..., 36:].reshape(1, 8, 8, 10)
        p[0, 1, 2, 9] = p[0, 2, 1, 9] = .7
        p[0, 1, 3, 9] = p[0, 3, 1, 9] = .1
        b = layer([y, x[3]])
        self.assertGreater(float(tf.reduce_max(tf.abs(a[0, 1]-b[0, 1]))), 1e-7)

    def test_models_receive_pair_gradients_and_keep_four_input_ppo_interface(self):
        for module in config.TRAIN_MODEL_MODULES:
            with self.subTest(module=module):
                tf.random.set_seed(71)
                state, _, _, settings, _ = fixture(powers=(-60., -65., -70.), module=module)
                model = model_for(settings)
                x = inputs(state); x[1] = tf.Variable(x[1])
                with tf.GradientTape(persistent=True) as tape:
                    actor, critic = model(x, training=False)
                    loss = tf.math.log(actor[0, 4, 5, 0]) + critic[0, 0]**2
                grad = tape.gradient(loss, x[1])
                self.assertAlmostEqual(float(tf.reduce_sum(actor)), 1., places=5)
                self.assertTrue(np.all(np.isfinite(critic)))
                self.assertTrue(np.all(np.isfinite(grad)))
                pair_grad = grad.numpy()[..., 36:].reshape(1, 8, 8, 10)
                self.assertGreater(np.max(np.abs(pair_grad[0, :3, 3:5, 9])), 1e-10)
                weights = tape.gradient(loss, model.trainable_variables)
                self.assertTrue(all(g is None or np.all(np.isfinite(g)) for g in weights))
                del tape
                tf.keras.backend.clear_session()

    def test_new_multiscale_and_bidirectional_models_roundtrip_and_ignore_live_config(self):
        for module in ('networks.gnn_cnn_multiscale.network', 'networks.gnn_cnn_bidirectional.network'):
            state, _, _, settings, _ = fixture(module=module)
            model = model_for(settings); x = inputs(state)
            expected = model(x, training=False)
            perm = [3, 1, 5, 0, 2, 4, 7, 6]
            for a, b in zip(expected, model(self.permute(state, perm), training=False)):
                np.testing.assert_allclose(a, b, atol=1e-6)
            with tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder)/'model.keras'); model.save(path)
                with patch.object(config, 'STATE_FEATURE_VERSION', 'sinr_gap_v2'):
                    restored = tf.keras.models.load_model(path, compile=False)
                    fresh = model_for(settings); fresh.load_weights(path)
                for network in (restored, fresh):
                    for a, b in zip(expected, network(x, training=False)):
                        np.testing.assert_allclose(a, b, atol=1e-6)
            tf.keras.backend.clear_session()
