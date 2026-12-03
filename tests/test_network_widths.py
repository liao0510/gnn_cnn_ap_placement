"""Width sweeps preserve checkpoint reconstruction and the real PPO interface."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
import config
from networks.catalog import MODELS
from networks.factory import build_network
from networks.settings import (LEGACY_DEFAULTS, resolve_network_settings,
                               snapshot_network_settings, network_variants)
from training_method.Experiment import create_run, validate_model_snapshot, latest_model
from training_method.Network_policy import build_policy_model, masked_log_probabilities
from training_method.PPO import PPOUpdater, PPOTransition
from training_method.State_schema import state_spec

MODULE = 'networks.gnn_cnn_multiscale.network'
CUSTOM = dict(
    CNN_LITE_CHANNELS=(6, 10, 14, 4, 6, 10), GNN_LITE_CHANNELS=(16, 16, 16),
    GNN_PAIR_CHANNELS=4, GNN_SPATIAL_CHANNELS=16, GNN_GLOBAL_CHANNELS=6,
    FUSION_CHANNELS=12, CRITIC_HIDDEN_UNITS=(24, 12),
    BIDIRECTIONAL_CONTEXT_CHANNELS=(10, 12, 6, 4),
    CNN_ONLY_CHANNELS=(8, 12, 16, 16), GNN_ONLY_CHANNELS=(16, 20, 24),
    GNN_ONLY_GLOBAL_UNITS=20, GNN_ONLY_SPATIAL_UNITS=16, BASELINE_CRITIC_UNITS=(24, 12),
    ATTENTION_CNN_CHANNELS=(6, 8, 10, 12), ATTENTION_CONTEXT_CHANNELS=16,
    ATTENTION_POOL_CHANNELS=4, ATTENTION_GNN_CHANNELS=(12, 16, 24),
    ATTENTION_GRAPH_UNITS=20, ATTENTION_GLOBAL_CHANNELS=6, ATTENTION_UNITS=8,
    ATTENTION_FUSION_CHANNELS=12, TRANSFORMER_WIDTH=24, TRANSFORMER_HEADS=3,
    TRANSFORMER_CNN_CHANNELS=(8, 6, 10))


def sample():
    rng = np.random.default_rng(8)
    nodes = np.zeros((1, 4, state_spec()['node_features']), np.float32)
    nodes[0, 0, 0] = 1
    nodes[0, 1:3, 1] = 1
    nodes[0, :3, 2:4] = [[.4, .3], [.2, .7], [.7, .1]]
    nodes[0, :3, 4:15] = rng.random((3, 11))
    return [rng.random((1, 7, 9, state_spec()['cnn_channels']), dtype=np.float32), nodes,
            np.eye(4, dtype=np.float32)[None], np.array([[1, 1, 1, 0]], np.float32)]


def metadata(settings):
    return dict(environment_version=config.ENVIRONMENT_VERSION,
                model_module=settings['MODEL_MODULE'], model_architecture=settings['MODEL_ARCHITECTURE'],
                training=settings)


class NetworkWidthTests(unittest.TestCase):
    def tearDown(self):
        tf.keras.backend.clear_session()

    def test_validation_and_legacy_defaults_are_independent_of_live_config(self):
        self.assertEqual(resolve_network_settings(), LEGACY_DEFAULTS)
        with patch.multiple(config, **CUSTOM):
            self.assertEqual(snapshot_network_settings({'training': {}}), LEGACY_DEFAULTS)
            self.assertEqual(resolve_network_settings()['GNN_SPATIAL_CHANNELS'], 16)
        for settings in ({'FUSION_CHANNELS': 0}, {'GNN_SPATIAL_CHANNELS': True},
                         {'GNN_LITE_CHANNELS': [32, 32]}, {'CNN_LITE_CHANNELS': None},
                         {'TRANSFORMER_WIDTH': 30, 'TRANSFORMER_HEADS': 4}, {'TYPO': 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                resolve_network_settings(settings)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            snapshot_network_settings({'training': {'GNN_SPATIAL_CHANNELS': 16},
                                       'network_settings': {'GNN_SPATIAL_CHANNELS': 8}})

    def test_nondefault_all_models_gradient_save_and_snapshot_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, module in enumerate(MODELS):
                with self.subTest(module=module), patch.multiple(config, MODEL_MODULE=module, **CUSTOM):
                    model = build_network()
                    saved = metadata(config.snapshot())
                    # Simulate JSON serialization of tuple settings.
                    saved['network_settings'] = resolve_network_settings()
                    saved = json.loads(json.dumps(saved))
                    x = sample()
                    with tf.GradientTape() as tape:
                        actor, critic = model(x, training=False)
                        loss = -tf.math.log(actor[0, 2, 3, 0]) + tf.reduce_mean(tf.square(critic - .4))
                    gradients = tape.gradient(loss, model.trainable_variables)
                    self.assertTrue(all(g is not None for g in gradients))
                    self.assertTrue(all(np.all(np.isfinite(tf.convert_to_tensor(g))) for g in gradients))
                    path = str(Path(folder)/('width_'+str(index)+'.keras'))
                    model.save(path)
                    with patch.multiple(config, **LEGACY_DEFAULTS):
                        fresh = build_network(snapshot=saved)
                        fresh.load_weights(path)
                    restored = tf.keras.models.load_model(path, compile=False)
                    for network in (fresh, restored):
                        for a, b in zip(model(x, training=False), network(x, training=False)):
                            np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
                    if module == MODULE:
                        self.assertEqual(model.get_layer('node_spatial_project').units, 16)
                        self.assertEqual(model.get_layer('exact_ap_client_features').output.shape[-1], 32)
                        self.assertEqual(model.get_layer('early_spatial_fusion').output.shape[-1], state_spec()['cnn_channels']+32)
                        self.assertEqual(model.get_layer('lite_features').filters, 10)
                    tf.keras.backend.clear_session()

    def test_legacy_weights_load_under_changed_live_widths_for_all_models(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, module in enumerate(MODELS):
                with self.subTest(module=module), patch.multiple(config, MODEL_MODULE=module, STATE_FEATURE_VERSION='interference_pairs_v6'):
                    model = build_network()
                    x = sample()
                    expected = model(x, training=False)
                    old = config.snapshot()
                    for key in LEGACY_DEFAULTS:
                        old.pop(key)
                    old = metadata(old)
                    path = str(Path(folder)/('legacy_'+str(index)+'.keras'))
                    model.save(path)
                    with patch.multiple(config, **CUSTOM):
                        fresh = build_network(snapshot=old)
                        fresh.load_weights(path)
                    self.assertEqual(fresh.count_params(), model.count_params())
                    for a, b in zip(expected, fresh(x, training=False)):
                        np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-5)
                    tf.keras.backend.clear_session()

    def test_nondefault_real_ppo_update(self):
        updates = dict(CUSTOM, MODEL_MODULE=MODULE, PPO_MINIBATCH_SIZE=2, TRAIN_MICROBATCH_SIZE=1,
                       PPO_EPOCHS=2, PPO_TARGET_KL=None, PRINT_MODEL_SUMMARY=False)
        with patch.multiple(config, **updates):
            model = build_network()
            policy = build_policy_model(model)
            updater = PPOUpdater(model, policy, tf.keras.optimizers.Adam(1e-4), config.snapshot())
            x = sample()
            state = {k: v[0] for k, v in zip(('map', 'nodes', 'adjacency', 'mask'), x)}
            legal = np.ones((7, 9), bool)
            logits, value = policy(x, training=False)
            logs = masked_log_probabilities(logits, legal[None]).numpy()
            rollout = [[PPOTransition(state, pos, reward, legal, float(logs[0, pos[1], pos[0], 0]),
                                      float(value[0, 0]), terminal)
                        for pos, reward, terminal in (((2, 3), .1, False), ((5, 4), .4, True))]]
            before = [v.numpy().copy() for v in model.trainable_variables]
            updater.train_rollout(rollout)
            self.assertEqual(int(updater.optimizer.iterations), 2)
            self.assertTrue(any(np.any(a != b.numpy()) for a, b in zip(before, model.trainable_variables)))
            self.assertTrue(np.isfinite(updater.last_update_metrics['mean_loss']))

    def test_run_snapshot_records_actual_widths_and_variant(self):
        with tempfile.TemporaryDirectory() as folder, patch.multiple(config, MODEL_MODULE=MODULE,
                NETWORK_VARIANT='custom', **CUSTOM):
            settings = config.snapshot()
            run = create_run(folder, 'test', 'model.keras', settings, {})
            saved = json.loads((run/'config.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['network_variant'], 'custom')
            self.assertEqual(saved['network_settings']['CNN_LITE_CHANNELS'], list(CUSTOM['CNN_LITE_CHANNELS']))
            self.assertEqual(snapshot_network_settings(saved), resolve_network_settings())
            with patch.multiple(config, **LEGACY_DEFAULTS):
                validate_model_snapshot(saved)
                self.assertEqual(build_network(snapshot=saved).get_layer('node_spatial_project').units, 16)

    def test_nondefault_training_single_and_batch_predict_use_saved_widths(self):
        import GNN_CNN_DRL_train as train
        import GNN_CNN_DRL_predict as single
        import GNN_CNN_DRL_predict_batch as batch
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            maps = root/'maps'; maps.mkdir()
            map_path = maps/'tiny.json'
            map_path.write_text(json.dumps({'wall_map': np.zeros((7, 9), int).tolist()}), encoding='utf-8')
            changes = dict(CUSTOM, MODEL_MODULE=MODULE, NETWORK_VARIANT='custom',
                           AP_AMOUNT=2, N_CLIENT=2, MAX_NODES=6, RANDOM_SEED=19,
                           ROLLOUT_EPISODES=1, PPO_MINIBATCH_SIZE=2, TRAIN_MICROBATCH_SIZE=1,
                           PPO_EPOCHS=1, VALIDATION_INTERVAL=1, VALIDATION_EPISODES=1,
                           CHECKPOINT_INTERVAL=0, PRINT_MODEL_SUMMARY=False, SHOW_TRAINING_PLOTS=False,
                           PREDICT_AP_COUNT=2, PREDICT_CLIENT_COUNT=2, PREDICT_CLIENT_POSITIONS=[(1,1),(7,5)],
                           PREDICT_MAP_PATH=str(map_path), PREDICT_OUTPUT_DIR=str(root/'single'),
                           SHOW_PREDICTION_PLOTS=False, PRINT_PREDICTION_MODEL_SUMMARY=False)
            with patch.multiple(config, **changes), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(train, 'plot_training_history'), patch.object(train, 'plot_validation_history'), \
                    patch.object(single, 'plot_prediction_results'), patch.object(batch, 'plot_batch_prediction_analysis'):
                train.run_training(map_dir=maps, episodes=1, model_dir=root/'models')
                checkpoint = latest_model(root/'models')
                with patch.multiple(config, **LEGACY_DEFAULTS):
                    report = single.run_prediction(checkpoint)
                    with patch.multiple(batch, MODEL_PATH=str(checkpoint), NUM_PREDICTIONS=1,
                            RANDOM_MAP_EACH_RUN=False, MAP_PATH=str(map_path), AP_COUNT=2, CLIENT_COUNT=2,
                            BOOTSTRAP_SAMPLES=100, SHOW_PLOTS=False, OUTPUT_DIRECTORY=str(root/'batch')):
                        result = batch.run_batch_predictions()
                saved = json.loads((checkpoint.parent/'config.json').read_text(encoding='utf-8'))
                evaluated = json.loads((Path(result['output_dir'])/'evaluation_config.json').read_text(encoding='utf-8'))
                for record in (saved, report, evaluated):
                    self.assertEqual(record['network_variant'], 'custom')
                    self.assertEqual(record['network_settings']['GNN_SPATIAL_CHANNELS'], 16)
                    self.assertEqual(tuple(record['network_settings']['GNN_LITE_CHANNELS']), (16,16,16))

    def test_width_sweep_crosses_modules_resets_overrides_and_restores_on_failure(self):
        import GNN_CNN_DRL_train as train
        modules = [MODULE, 'networks.gnn_cnn_network.network']
        variants = [{'name': 'wider', 'GNN_SPATIAL_CHANNELS': 16, 'FUSION_CHANNELS': 24},
                    {'name': 'base'}]
        seen = []
        def record():
            seen.append((config.MODEL_MODULE, config.NETWORK_VARIANT,
                         config.GNN_SPATIAL_CHANNELS, config.FUSION_CHANNELS))
        with patch.multiple(config, MODEL_MODULE=MODULE, TRAIN_MODEL_MODULES=modules,
                TRAIN_NETWORK_VARIANTS=variants), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(train, 'run_training', side_effect=record):
                train.run_configured_training()
            self.assertEqual(seen, [(m, name, spatial, fusion) for m in modules
                                    for name, spatial, fusion in (('wider', 16, 24), ('base', 8, 16))])
            self.assertEqual(config.MODEL_MODULE, MODULE)
            self.assertEqual(config.NETWORK_VARIANT, 'default')
            self.assertEqual(resolve_network_settings(), LEGACY_DEFAULTS)
            with patch.object(train, 'run_training', side_effect=RuntimeError('stop')):
                with self.assertRaises(RuntimeError):
                    train.run_configured_training()
            self.assertEqual(resolve_network_settings(), LEGACY_DEFAULTS)
            self.assertEqual(config.NETWORK_VARIANT, 'default')
        # None module list still runs all requested width variants for one model.
        with patch.multiple(config, TRAIN_MODEL_MODULES=None, TRAIN_NETWORK_VARIANTS=variants), \
                patch.object(train, 'run_training') as run, contextlib.redirect_stdout(io.StringIO()):
            train.run_configured_training()
            self.assertEqual(run.call_count, 2)

    def test_bad_sweep_rejected_before_any_training(self):
        import GNN_CNN_DRL_train as train
        for variants in ([], [{'name': 'bad', 'GNN_SPATIAL_CHANNELS': 0}],
                         [{'name': 'typo', 'GNN_SPATIAL_CHANNEL': 16}],
                         [{'name': 'a'}, {'name': 'a'}]):
            with patch.object(config, 'TRAIN_NETWORK_VARIANTS', variants), \
                    patch.object(train, 'run_training') as run, self.assertRaises(ValueError):
                train.run_configured_training()
            run.assert_not_called()
        variants = [{'name': 'bad_residual', 'GNN_LITE_CHANNELS': (16, 24, 32)}]
        with patch.multiple(config, TRAIN_NETWORK_VARIANTS=variants,
                TRAIN_MODEL_MODULES=[MODULE, 'networks.gnn_cnn_bidirectional.network']), \
                patch.object(train, 'run_training') as run:
            with self.assertRaisesRegex(ValueError, 'equal GNN_LITE_CHANNELS'):
                train.run_configured_training()
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
