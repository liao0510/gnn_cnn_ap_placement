"""Early node-field spatial paths, legacy weights and input version roundtrips."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
import config
from networks.factory import build_network
from training_method.State_schema import LEGACY_STATE_VERSION, GAP_STATE_VERSION
from training_method.AP_context_features import MARGIN_NODE_FEATURES, MARGIN_STATE_VERSION
from training_method.Network_policy import build_policy_model
from training_method.Experiment import create_run, model_snapshot


def sample(features, h=17, w=19):
    rng = np.random.default_rng(91)
    nodes = rng.random((1, 4, features), dtype=np.float32)
    nodes[..., :2] = 0
    nodes[0, 0, 0] = 1
    nodes[0, 1:3, 1] = 1
    return [rng.random((1, h, w, 9), dtype=np.float32), nodes,
            np.eye(4, dtype=np.float32)[None], np.array([[1, 1, 1, 0]], dtype=np.float32)]


class EarlyMultiscaleTests(unittest.TestCase):
    def setUp(self):
        # Freeze this historic v4 regression; v6 has separate pair tests.
        active = patch.object(config, 'STATE_FEATURE_VERSION', MARGIN_STATE_VERSION)
        active.start()
        self.addCleanup(active.stop)

    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_node_fields_have_a_direct_coarse_spatial_path_beyond_one_grid_cell(self):
        model = build_network()
        self.assertEqual(model.get_layer('early_spatial_fusion').output_shape[-1], 25)
        # Exclude the graph broadcast AND the uniform global CNN summary. This
        # proves a spatial coarse path, not merely global dependence on nodes.
        encoder = tf.keras.Model(model.get_layer('early_spatial_fusion').output,
                                 model.get_layer('lite_restore_grid').output)
        for layer in encoder.layers:
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)):
                layer.set_weights([np.full_like(weight, .02) for weight in layer.get_weights()])
        raster = tf.Variable(np.full((1, 65, 81, 25), .1, np.float32))
        with tf.GradientTape() as tape:
            value = encoder(raster, training=False)[0, 20, 40, 0]
        gradient = tape.gradient(value, raster).numpy()
        self.assertTrue(np.all(np.isfinite(gradient)))
        self.assertGreater(gradient[0, 20, 20, 17], 0)  # client node field 2m away
        self.assertGreater(gradient[0, 20, 20, 9], 0)   # AP node field 2m away

    def test_four_ablation_combinations_choose_correct_feature_width(self):
        for module in ('networks.gnn_cnn_network.network', 'networks.gnn_cnn_multiscale.network'):
            for version, width in ((LEGACY_STATE_VERSION, 15), (GAP_STATE_VERSION, 21)):
                with patch.multiple(config, MODEL_MODULE=module, STATE_FEATURE_VERSION=version):
                    model = build_network()
                    self.assertEqual(model.inputs[1].shape[-1], width)
                    actor, critic = model(sample(width), training=False)
                    self.assertEqual(tuple(actor.shape), (1, 17, 19, 1))
                    self.assertTrue(np.all(np.isfinite(critic)))
                    self.assertAlmostEqual(float(tf.reduce_sum(actor)), 1, places=5)

    def test_old_metadata_without_feature_version_rebuilds_15_feature_checkpoint(self):
        legacy = {'environment_version': config.ENVIRONMENT_VERSION,
                  'model_architecture': 'gnn_cnn_spatial_lite_v1',
                  'model_module': 'networks.gnn_cnn_network.network', 'training': {}}
        model = build_network(snapshot=legacy)
        expected = build_policy_model(model)(sample(15), training=False)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'old.keras'); model.save(path)
            restored = build_network(snapshot=legacy); restored.load_weights(path)
            for left, right in zip(expected, build_policy_model(restored)(sample(15), training=False)):
                np.testing.assert_array_equal(left, right)
        self.assertEqual(model.inputs[1].shape[-1], 15)
        with self.assertRaisesRegex(ValueError, 'dimensions conflict'):
            build_network(node_features=21, snapshot=legacy)

    def test_new_model_snapshot_and_full_serialization_roundtrip(self):
        model = build_network()
        expected = build_policy_model(model)(sample(MARGIN_NODE_FEATURES), training=False)
        with tempfile.TemporaryDirectory() as folder:
            run = create_run(folder, 'new', 'model.keras', config.snapshot(), {})
            path = run / 'model.keras'; model.save(str(path))
            saved = model_snapshot(path)
            self.assertEqual(saved['state_features']['node_features'], MARGIN_NODE_FEATURES)
            self.assertEqual(saved['state_features']['version'], MARGIN_STATE_VERSION)
            restored = tf.keras.models.load_model(str(path), compile=False)
            with patch.object(config, 'STATE_FEATURE_VERSION', LEGACY_STATE_VERSION):
                fresh = build_network(snapshot=saved)
            fresh.load_weights(str(path))
            for network in (fresh, restored):
                for left, right in zip(expected, build_policy_model(network)(sample(MARGIN_NODE_FEATURES), training=False)):
                    np.testing.assert_allclose(left, right, atol=1e-6)
