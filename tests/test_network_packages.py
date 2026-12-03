"""Architecture selection, PPO compatibility, serialization and real workflows."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
import config
from networks.catalog import MODELS, DEFAULT_MODULE, model_spec, snapshot_spec
from networks.factory import build_network
from networks.common.lightweight import NodeRaster
from training_method.Experiment import create_run, latest_model, validate_model_snapshot
from training_method.Network_policy import build_policy_model, masked_log_probabilities
from training_method.Network_state import CNN_CHANNELS, NODE_FEATURES
from training_method.State_schema import state_spec


def sample(height=7, width=9):
    rng = np.random.default_rng(44)
    nodes = rng.random((1, 5, state_spec()['node_features']), dtype=np.float32)
    nodes[..., :2] = 0
    nodes[0, 0, 0] = 1
    nodes[0, 1:3, 1] = 1
    return [rng.random((1, height, width, state_spec()['cnn_channels']), dtype=np.float32), nodes,
            np.eye(5, dtype=np.float32)[None], np.array([[1, 1, 1, 0, 0]], np.float32)]


class NetworkPackageTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_config_path_alone_selects_architecture_and_snapshot(self):
        for module, (version, _) in MODELS.items():
            with self.subTest(module=module), patch.object(config, 'MODEL_MODULE', module):
                version = model_spec(module)['architecture']
                self.assertEqual(config.MODEL_ARCHITECTURE, version)
                self.assertEqual(config.snapshot()['MODEL_ARCHITECTURE'], version)
                model = build_network()
                self.assertEqual(model.model_module, module)
                self.assertEqual(model.model_architecture, version)
        with patch.object(config, 'MODEL_MODULE', 'nonexistent.network'):
            with self.assertRaisesRegex(ValueError, 'MODEL_MODULE'):
                config.snapshot()

    def test_all_models_support_tiny_odd_rectangular_grids_and_masked_policy(self):
        for module in MODELS:
            with self.subTest(module=module):
                model = build_network(model_module=module)
                policy = build_policy_model(model)
                for h, w in ((1, 1), (7, 9)):
                    inputs = sample(h, w)
                    actor, critic = model(inputs, training=False)
                    self.assertEqual(tuple(actor.shape), (1, h, w, 1))
                    self.assertEqual(tuple(critic.shape), (1, 1))
                    self.assertTrue(np.all(np.isfinite(critic)))
                    self.assertTrue(np.all(np.isfinite(actor)))
                    self.assertAlmostEqual(float(tf.reduce_sum(actor)), 1., places=5)
                    mask = np.ones((1, h, w), bool)
                    if h*w > 1:
                        mask[0, 0, 0] = False
                    logits, _ = policy(inputs, training=False)
                    logp = masked_log_probabilities(logits, mask).numpy()
                    self.assertAlmostEqual(float(np.exp(logp).sum()), 1., places=5)
                    if h*w > 1:
                        self.assertTrue(np.isneginf(logp[0, 0, 0, 0]))
                tf.keras.backend.clear_session()

    def test_all_models_have_finite_gradients_for_ppo_actor_and_critic(self):
        for module in MODELS:
            with self.subTest(module=module):
                model = build_network(model_module=module)
                policy = build_policy_model(model)
                with tf.GradientTape() as tape:
                    logits, value = policy(sample(), training=False)
                    logp = masked_log_probabilities(logits, np.ones((1, 7, 9), bool))
                    loss = -logp[0, 3, 4, 0] + tf.reduce_mean(tf.square(value-0.4))
                gradients = tape.gradient(loss, model.trainable_variables)
                self.assertTrue(all(g is not None for g in gradients))
                self.assertTrue(all(np.all(np.isfinite(tf.convert_to_tensor(g))) for g in gradients))
                before = [v.numpy().copy() for v in model.trainable_variables]
                tf.keras.optimizers.Adam(1e-4).apply_gradients(zip(gradients, model.trainable_variables))
                self.assertTrue(any(np.any(a != b.numpy()) for a, b in zip(before, model.trainable_variables)))
                tf.keras.backend.clear_session()

    def test_all_models_full_save_and_weight_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, module in enumerate(MODELS):
                with self.subTest(module=module):
                    model = build_network(model_module=module)
                    expected = build_policy_model(model)(sample(), training=False)
                    path = str(Path(folder)/('model_'+str(index)+'.keras'))
                    model.save(path)
                    fresh = build_network(model_module=module)
                    fresh.load_weights(path)
                    restored = tf.keras.models.load_model(path, compile=False)
                    for network in (fresh, restored):
                        actual = build_policy_model(network)(sample(), training=False)
                        for left, right in zip(expected, actual):
                            np.testing.assert_allclose(left, right, atol=1e-6, rtol=1e-5)
                    tf.keras.backend.clear_session()

    def test_new_models_ignore_padded_nodes_and_lite_has_no_attention(self):
        for module in ('networks.gnn_cnn_network.network', 'networks.transformer_network.network'):
            model = build_network(model_module=module)
            a = sample()
            b = [x.copy() for x in a]
            b[1][:, 3:] = 100.
            for left, right in zip(model(a, training=False), model(b, training=False)):
                np.testing.assert_allclose(left, right, atol=1e-6)
            if module == 'networks.gnn_cnn_network.network':
                self.assertFalse(any('attention' in layer.__class__.__name__.lower()
                                     for layer in model.submodules))

    def test_node_raster_preserves_exact_locations_and_gradient(self):
        inputs = sample()
        inputs[1][0, 0, 2:4] = [1., 0.]
        inputs[1][0, 1, 2:4] = [0., 1.]
        inputs[1][0, 2, 2:4] = [.5, .5]
        embedding = tf.Variable(np.ones((1, 5, 2), np.float32))
        with tf.GradientTape() as tape:
            raster = NodeRaster()([embedding, inputs[1], inputs[3], inputs[0]])
            loss = tf.reduce_sum(raster)
        self.assertEqual(tuple(raster.shape), (1, 7, 9, 4))
        np.testing.assert_array_equal(raster[0, 0, 8, :2], [1, 1])
        np.testing.assert_array_equal(raster[0, 6, 0, 2:], [1, 1])
        np.testing.assert_array_equal(tape.gradient(loss, embedding)[0, 3:], 0)

    def test_metadata_old_v4_inference_selection_and_conflicts(self):
        old = {'environment_version': config.ENVIRONMENT_VERSION,
               'model_architecture': MODELS[DEFAULT_MODULE][0], 'training': {}}
        self.assertEqual(snapshot_spec(old)['module'], DEFAULT_MODULE)
        with patch.object(config, 'MODEL_MODULE', 'networks.cnn_network.network'):
            validate_model_snapshot(old, require_selected=False)
            with self.assertRaises(ValueError):
                validate_model_snapshot(old)
            restored = build_network(snapshot=old)
            self.assertEqual(restored.model_module, DEFAULT_MODULE)
        bad = dict(old, model_module='networks.cnn_network.network')
        with self.assertRaisesRegex(ValueError, 'disagree'):
            validate_model_snapshot(bad, require_selected=False)

    def test_latest_model_filters_selected_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = {}
            for module in MODELS:
                with patch.object(config, 'MODEL_MODULE', module):
                    run = create_run(folder, 'model', 'model.keras', config.snapshot(), {})
                    (run/'model.keras').touch()
                    runs[module] = run
                    metadata = json.loads((run/'config.json').read_text(encoding='utf-8'))
                    self.assertEqual(metadata['model_module'], module)
            for module, run in runs.items():
                with patch.object(config, 'MODEL_MODULE', module):
                    self.assertEqual(latest_model(folder), run/'model.keras')


class ModelWorkflowTests(unittest.TestCase):
    def test_all_registered_models_train_validate_predict_and_batch_with_real_environment(self):
        import GNN_CNN_DRL_train as train
        import GNN_CNN_DRL_predict as single
        import GNN_CNN_DRL_predict_batch as batch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            maps = root/'maps'; maps.mkdir()
            map_path = maps/'tiny.json'
            walls = np.zeros((7, 9), int)
            map_path.write_text(json.dumps({'wall_map': walls.tolist()}), encoding='utf-8')
            for index, module in enumerate(MODELS):
                with self.subTest(module=module):
                    output = root/str(index)
                    updates = dict(MODEL_MODULE=module, AP_AMOUNT=2, N_CLIENT=2, MAX_NODES=6,
                        RANDOM_SEED=19, ROLLOUT_EPISODES=1, PPO_MINIBATCH_SIZE=2,
                        TRAIN_MICROBATCH_SIZE=2, PPO_EPOCHS=1, VALIDATION_INTERVAL=1,
                        VALIDATION_EPISODES=1, CHECKPOINT_INTERVAL=0, PRINT_MODEL_SUMMARY=False,
                        SHOW_TRAINING_PLOTS=False, PREDICT_AP_COUNT=2, PREDICT_CLIENT_COUNT=2,
                        PREDICT_CLIENT_POSITIONS=[(1, 1), (7, 5)], PREDICT_MAP_PATH=str(map_path),
                        PREDICT_OUTPUT_DIR=str(output/'single'), SHOW_PREDICTION_PLOTS=False,
                        PRINT_PREDICTION_MODEL_SUMMARY=False)
                    with patch.multiple(config, **updates), contextlib.redirect_stdout(io.StringIO()):
                        history = train.run_training(map_dir=maps, episodes=1, model_dir=output/'models')
                        checkpoint = latest_model(output/'models')
                        # An explicit checkpoint wins over a later live config change.
                        other = 'networks.cnn_network.network' if module != 'networks.cnn_network.network' else DEFAULT_MODULE
                        with patch.object(config, 'MODEL_MODULE', other):
                            report = single.run_prediction(checkpoint)
                            with patch.multiple(batch, MODEL_PATH=str(checkpoint), NUM_PREDICTIONS=1,
                                RANDOM_MAP_EACH_RUN=False, MAP_PATH=str(map_path), AP_COUNT=2,
                                CLIENT_COUNT=2, BOOTSTRAP_SAMPLES=100, SHOW_PLOTS=False,
                                OUTPUT_DIRECTORY=str(output/'batch')), \
                                    patch.object(batch, 'plot_batch_prediction_analysis') as plot:
                                result = batch.run_batch_predictions()
                        self.assertEqual(len(history['episode']), 2)
                        self.assertEqual(report['model_module'], module)
                        self.assertEqual(len(report['ap_positions']), 2)
                        self.assertTrue(report['network']['mesh_connected'])
                        self.assertTrue(all(row['new_ap_connected'] for row in report['history']))
                        self.assertEqual(len(result['trials']), 1)
                        for method in ('gnn_cnn', 'random'):
                            self.assertEqual(result['trials'][0][method]['metrics']['mesh_connectivity'], 1.)
                        self.assertEqual(plot.call_args.kwargs['model_label'], model_spec(module)['label'])
                        metadata = json.loads((Path(result['output_dir'])/'evaluation_config.json').read_text(encoding='utf-8'))
                        self.assertEqual(metadata['model_module'], module)
                        self.assertEqual(metadata['model_architecture'], model_spec(module)['architecture'])
                    tf.keras.backend.clear_session()
