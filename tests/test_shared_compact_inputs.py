"""Compact v6 features remain available to all ablations and old checkpoints."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

import config
from config_radio import ChannelConfig
from networks.catalog import MODELS, SHARED_INPUT_ARCHITECTURES, model_spec, snapshot_spec
from networks.factory import build_network
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.State_schema import state_spec
from training_method.Experiment import validate_model_snapshot


def fixture(module):
    with patch.multiple(config, MODEL_MODULE=module, MAX_NODES=8,
                        STATE_FEATURE_VERSION='interference_pairs_v6'):
        settings = config.snapshot()
    walls = np.zeros((9, 11), np.float32)
    aps, clients = [(0, 0), (1, 0)], [(7, 2), (4, 6)]
    cfg = ChannelConfig()
    net = run_network_environment(aps, clients, [100., 100.],
        [np.full(walls.shape, p) for p in (-40., -60.)], cfg)
    state = build_state(walls, walls, aps, clients, [100., 100.],
        np.full(walls.shape, -40.), net, 2, 5, 8, feature_settings=settings, channel_cfg=cfg)
    saved = dict(training=settings, model_module=module, environment_version=config.ENVIRONMENT_VERSION,
                 model_architecture=model_spec(module, settings['STATE_FEATURE_VERSION'])['architecture'],
                 state_features=state_spec(settings))
    return [state[k][None] for k in ('map', 'nodes', 'adjacency', 'mask')], saved


class SharedCompactInputTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_all_five_models_use_compact_map_node_and_graph_inputs(self):
        for module in config.TRAIN_MODEL_MODULES:
            with self.subTest(module=module):
                tf.keras.utils.set_random_seed(19)
                x, saved = fixture(module)
                model = build_network(snapshot=saved)
                self.assertEqual(tuple(model.inputs[0].shape)[-1], 9)
                self.assertEqual(tuple(model.inputs[1].shape)[-1], 36+8*10)
                baseline = model(x, training=False)
                self.assertAlmostEqual(float(tf.reduce_sum(baseline[0])), 1., places=5)
                for source in range(3):
                    changed = [v.copy() for v in x]
                    if source == 0:
                        changed[0][0, 4:8, 4:9, 0] += .7
                    elif source == 1:
                        # Each baseline must use observed AP-client relations.
                        pairs = changed[1][..., 36:].reshape(1, 8, 8, 10)
                        pairs[0, 1, 2:4, 9] += .7
                        pairs[0, 2:4, 1, 9] += .7
                    else:
                        changed[2][0, 0, 1] = changed[2][0, 1, 0] = 0.
                    result = model(changed, training=False)
                    self.assertTrue(all(np.all(np.isfinite(v)) for v in result))
                    self.assertTrue(any(np.max(np.abs(a-b)) > 1e-8
                                        for a, b in zip(baseline, result)), source)
                tf.keras.backend.clear_session()

    def test_historic_v6_adapters_stay_disabled_when_reconstructing_saved_models(self):
        adapter_layers = {
            'networks.cnn_network.network': 'pointwise_node_project',
            'networks.gnn_network.network': 'map_patch_averages',
            'networks.transformer_network.network': 'node_edge_inputs',
        }
        with tempfile.TemporaryDirectory() as folder:
            for index, module in enumerate(SHARED_INPUT_ARCHITECTURES):
                with self.subTest(module=module):
                    x, saved = fixture(module)
                    shared = build_network(snapshot=saved)
                    shared.get_layer(adapter_layers[module])
                    old = dict(saved, model_architecture=MODELS[module][0],
                               training=dict(saved['training'], MODEL_ARCHITECTURE=MODELS[module][0]))
                    self.assertEqual(snapshot_spec(old)['architecture'], MODELS[module][0])
                    with patch.object(config, 'MODEL_MODULE', module):
                        validate_model_snapshot(old, require_selected=False)
                        with self.assertRaisesRegex(ValueError, 'architecture'):
                            validate_model_snapshot(old)
                    legacy = build_network(snapshot=old)
                    with self.assertRaises(ValueError):
                        legacy.get_layer(adapter_layers[module])
                    expected = legacy(x, training=False)
                    path = str(Path(folder)/('legacy_'+str(index)+'.h5'))
                    legacy.save_weights(path)
                    with patch.object(config, 'STATE_FEATURE_VERSION', 'resource_pressure_v7'):
                        restored = build_network(snapshot=old)
                        restored.load_weights(path)
                    for a, b in zip(expected, restored(x, training=False)):
                        np.testing.assert_allclose(a, b, atol=1e-6)
                    tf.keras.backend.clear_session()


if __name__ == '__main__':
    unittest.main()
