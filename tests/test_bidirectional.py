"""Bidirectional fusion: link semantics, equivariance and checkpoint compatibility."""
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
from networks.gnn_cnn_bidirectional.layers import ExactNodeSample, NodeRelations
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.State_schema import state_spec

MODULE = 'networks.gnn_cnn_bidirectional.network'


def fixture(powers=(-60., -65., -70.), clients=((7, 1), (3, 6)), slots=8):
    cfg = ChannelConfig()
    aps = [(i, 0) for i in range(len(powers))]
    walls = np.zeros((9, 11))
    network = run_network_environment(aps, clients, [100.] * len(clients),
        [np.full(walls.shape, power) for power in powers], cfg)
    with patch.multiple(config, MODEL_MODULE=MODULE, MAX_NODES=slots, STATE_FEATURE_VERSION='sinr_gap_v2'):
        settings = config.snapshot()
    state = build_state(walls, walls, aps, clients, [100.] * len(clients),
        np.full(walls.shape, -50.), network, len(aps), 5, slots,
        feature_settings=settings, channel_cfg=cfg)
    return state, network, settings, (walls, aps, clients, cfg)


def inputs(state):
    return [state[key][None] for key in ('map', 'nodes', 'adjacency', 'mask')]


def packed_model(settings):
    from networks.catalog import model_spec
    return build_network(snapshot={'training': settings, 'model_module': MODULE,
        'model_architecture': model_spec(MODULE, settings['STATE_FEATURE_VERSION'])['architecture'], 'state_features': state_spec(settings)})


class BidirectionalTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_selection_is_versioned_and_same_input_ablation_is_available(self):
        original = config.snapshot()
        self.assertEqual(state_spec(original)['version'], original['STATE_FEATURE_VERSION'])
        with patch.multiple(config, MODEL_MODULE=MODULE, MAX_NODES=8, STATE_FEATURE_VERSION='sinr_margin_v4'):
            self.assertEqual(state_spec()['node_features'], 99)
            self.assertEqual(state_spec()['relation_slots'], 8)
            with patch.object(config, 'BIDIRECTIONAL_LINK_FEATURES', False):
                self.assertEqual(state_spec()['node_features'], 35)
                self.assertEqual(build_network().inputs[1].shape[-1], 35)
        self.assertEqual(config.snapshot(), original)

    def test_all_current_links_are_retained_without_changing_existing_state_or_physics(self):
        state, net, settings, (walls, aps, clients, cfg) = fixture()
        original = copy.deepcopy(net)
        old = build_state(walls, walls, aps, clients, [100.] * len(clients),
            np.full(walls.shape, -50.), net, len(aps), 5, 8,
            feature_settings=dict(settings, STATE_FEATURE_VERSION='sinr_gap_v2'), channel_cfg=cfg)
        for key in ('map', 'adjacency', 'mask'):
            np.testing.assert_array_equal(state[key], old[key])
        np.testing.assert_array_equal(state['nodes'][:, :21], old['nodes'])
        pairs = state['nodes'][:, 21:].reshape(8, 8, 8)
        for c in range(len(clients)):
            for ap in range(len(aps)):
                row = pairs[len(aps)+c, ap]
                self.assertEqual(row[0], 1.)
                np.testing.assert_array_equal(row, pairs[ap, len(aps)+c])
                self.assertEqual(row[5], float(net['client_links'][c]['links'][ap]['link_valid']))
                self.assertEqual(row[6], float(net['allocation_results'][c]['ap'] == ap))
        self.assertLess(pairs[3, 0, 3], 0.)  # below-threshold link is still represented
        np.testing.assert_array_equal(pairs[5:], 0.)
        np.testing.assert_array_equal(pairs[:, 5:], 0.)
        for key in ('allocation_results', 'client_links', 'network_summary'):
            self.assertEqual(net[key], original[key])

    def test_exact_sampling_uses_original_grid_locations_and_masks_gradients(self):
        features = tf.Variable(np.arange(12, dtype=np.float32).reshape(1, 3, 4, 1))
        nodes = np.zeros((1, 3, 21), np.float32)
        nodes[0, :, 2:4] = [(1., 0.), (0., 1.), (.5, .5)]
        with tf.GradientTape() as tape:
            result = ExactNodeSample()([features, nodes, np.array([[1., 1., 0.]])])
            total = tf.reduce_sum(result)
        np.testing.assert_array_equal(result[0, :, 0], [3., 8., 0.])
        self.assertEqual(np.count_nonzero(tape.gradient(total, features)), 2)

    def test_failed_links_join_reasoning_graph_without_becoming_physical_links(self):
        state, _, _, _ = fixture()
        x = inputs(state)
        relation, edges = NodeRelations(slots=8)([x[1][..., :21], x[1], x[2], x[3]])
        self.assertEqual(state['adjacency'][3, 0], 0.)
        self.assertEqual(edges[0, 3, 0], 1.)
        self.assertLess(relation[0, 3, 0, 3], 0.)
        np.testing.assert_array_equal(edges[0, 5:], 0.)

    def test_model_is_node_permutation_and_padding_invariant(self):
        state, _, settings, _ = fixture()
        model = packed_model(settings)
        x = inputs(state)
        expected = model(x, training=False)
        perm = np.array([3, 0, 4, 2, 1, 7, 5, 6])
        y = [a.copy() for a in x]
        y[1] = x[1][:, perm].copy()
        pair = x[1][..., 21:].reshape(1, 8, 8, 8)
        y[1][..., 21:] = pair[:, perm][:, :, perm].reshape(1, 8, 64)
        y[2] = x[2][:, perm][:, :, perm]
        y[3] = x[3][:, perm]
        for a, b in zip(expected, model(y, training=False)):
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
        y = [a.copy() for a in x]
        y[1][:, 5:] = 100.
        y[1][..., 21:].reshape(1, 8, 8, 8)[:, :, 5:] = 100.
        for a, b in zip(expected, model(y, training=False)):
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)

    def test_link_sinr_has_a_finite_nonzero_gradient_to_actor_critic(self):
        state, _, settings, _ = fixture()
        model = packed_model(settings)
        x = inputs(state); x[1] = tf.Variable(x[1])
        with tf.GradientTape() as tape:
            actor, critic = model(x, training=False)
            loss = tf.math.log(actor[0, 4, 5, 0]) + critic[0, 0]
        gradient = tape.gradient(loss, x[1]).numpy()[..., 21:].reshape(1, 8, 8, 8)
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertGreater(np.max(np.abs(gradient[0, :3, 3:5, 2])), 1e-9)

    def test_empty_AP_or_client_population_is_finite(self):
        for powers, clients in (((), ((7, 1), (3, 6))), ((-50.,), ())):
            state, _, settings, _ = fixture(powers, clients)
            for result in packed_model(settings)(inputs(state)):
                self.assertTrue(np.all(np.isfinite(result)))

    def test_packed_model_save_and_load_under_different_live_selection(self):
        state, _, settings, _ = fixture()
        model = packed_model(settings)
        expected = model(inputs(state), training=False)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder)/'packed.keras')
            model.save(path)
            with patch.object(config, 'MODEL_MODULE', 'networks.cnn_network.network'):
                restored = tf.keras.models.load_model(path, compile=False)
                fresh = packed_model(settings)
                fresh.load_weights(path)
            for network in (restored, fresh):
                for a, b in zip(expected, network(inputs(state), training=False)):
                    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)

    def test_training_entry_honors_config_and_restores_sweep_selection(self):
        import GNN_CNN_DRL_train as train
        with patch.multiple(config, MODEL_MODULE=MODULE, TRAIN_MODEL_MODULES=None), \
                patch.object(train, 'run_training', return_value='done') as run:
            self.assertEqual(train.run_configured_training(), 'done')
            run.assert_called_once_with()
            self.assertEqual(config.MODEL_MODULE, MODULE)
        modules = ['networks.gnn_cnn_multiscale.network', MODULE]
        seen = []
        with patch.multiple(config, MODEL_MODULE=MODULE, TRAIN_MODEL_MODULES=modules), \
                patch.object(train, 'run_training', side_effect=lambda: seen.append(config.MODEL_MODULE)):
            train.run_configured_training()
            self.assertEqual(config.MODEL_MODULE, MODULE)
        self.assertEqual(seen, modules)
        with patch.multiple(config, MODEL_MODULE=MODULE, TRAIN_MODEL_MODULES=modules), \
                patch.object(train, 'run_training', side_effect=RuntimeError('stop')):
            with self.assertRaises(RuntimeError): train.run_configured_training()
            self.assertEqual(config.MODEL_MODULE, MODULE)
