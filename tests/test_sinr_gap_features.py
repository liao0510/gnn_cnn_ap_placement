"""Client deficit semantics, actual RU rates, and versioned state compatibility."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import config
import config_radio as radio
from config_radio import ChannelConfig
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.State_schema import state_spec, LEGACY_STATE_VERSION, GAP_STATE_VERSION
from training_method.Client_gap_features import client_gap_rows, required_sinr
from training_method.Experiment import create_run, latest_model, validate_model_snapshot
from networks.catalog import model_spec


class GapFeatureTests(unittest.TestCase):
    def net(self, powers, count=1, demand=100., cfg=None, efficiency=.7):
        cfg = ChannelConfig() if cfg is None else cfg
        aps = [(i, 0) for i in range(len(powers))]
        clients = [(7, i + 1) for i in range(count)]
        maps = [np.full((max(10, count + 1), 10), value, dtype=float) for value in powers]
        return (aps, clients, run_network_environment(aps, clients, [demand] * count, maps, cfg,
                                                      mac_efficiency=efficiency), cfg)

    def state(self, powers, count=1, demand=100., cfg=None, efficiency=.7, settings=None):
        aps, clients, net, cfg = self.net(powers, count, demand, cfg, efficiency)
        walls = np.zeros((max(10, count + 1), 10))
        settings = dict(config.snapshot(), STATE_FEATURE_VERSION=GAP_STATE_VERSION) if settings is None else settings
        state = build_state(walls, walls, aps, clients, [demand] * count,
                            np.full(walls.shape, -50.), net, len(aps), 5, 64,
                            feature_settings=settings, channel_cfg=cfg, mac_efficiency=efficiency)
        return state, net, len(aps), cfg

    def test_unassociated_best_candidate_is_preserved_below_threshold(self):
        state, net, first, cfg = self.state([-60., -65., -70.])
        gap = client_gap_rows(net, cfg)[0]
        self.assertEqual(net['connected_AP'], [-1])
        self.assertAlmostEqual(gap['best_sinr_db'], 3.790066426497088)
        self.assertAlmostEqual(gap['access_gap_db'], 4 - 3.790066426497088)
        self.assertEqual(state['nodes'].shape, (64, 21))
        self.assertEqual(state['nodes'][first, 5], 0)  # legacy serving-SINR placeholder stays intact
        self.assertAlmostEqual(state['nodes'][first, 15], (3.790066426497088 + 40) / 80, places=6)
        self.assertEqual(state['nodes'][first, 16], 1)
        self.assertAlmostEqual(state['nodes'][first, 17], gap['access_gap_db'] / 40, places=6)
        np.testing.assert_array_equal(state['nodes'][first, 18:21], [0, 0, 0])
        np.testing.assert_array_equal(state['nodes'][:first, 15:], 0)  # client fields do not impersonate AP data
        np.testing.assert_array_equal(state['nodes'][first+1:, 15:], 0)

    def test_best_candidate_excludes_outside_mesh_AP_but_keeps_its_interference(self):
        maps = [np.full((3, 8), -50.) for _ in range(3)]
        maps[0][0, 1:3] = -200.
        maps[1][0, 0] = maps[2][0, 0] = -200.
        for signal, power in zip(maps, [-30., -40., -60.]): signal[1, 7] = power
        cfg = ChannelConfig()
        net = run_network_environment([(0, 0), (1, 0), (2, 0)], [(7, 1)], [100.], maps, cfg)
        self.assertEqual(net['in_mesh'], [False, True, True])
        self.assertEqual(net['connected_AP'], [-1])
        gap = client_gap_rows(net, cfg)[0]
        self.assertEqual(gap['best_ap'], 1)
        self.assertGreater(gap['access_gap_db'], 14.)
        self.assertIn(0, net['client_links'][0]['links'][1]['interfering_aps'])

    def test_incomplete_candidate_data_is_rejected(self):
        _, _, net, cfg = self.net([-60.])
        net['client_links'] = []
        with self.assertRaisesRegex(ValueError, 'every client'):
            client_gap_rows(net, cfg)

    def test_connected_242_tone_client_exposes_sinr_needed_for_full_original_demand(self):
        state, net, first, cfg = self.state([-57.20910013008056], count=3)
        gap = client_gap_rows(net, cfg)[0]
        self.assertEqual(net['allocation_results'][0]['ru_tones'], 242)
        self.assertEqual(gap['required_sinr_db'], 37.)
        self.assertAlmostEqual(gap['demand_gap_db'], 6.24, places=6)
        self.assertEqual(state['nodes'][first, 17], 0)
        self.assertAlmostEqual(state['nodes'][first, 18], 6.24 / 40, places=6)
        np.testing.assert_array_equal(state['nodes'][first, 19:21], [1, 1])
        self.assertGreater(state['nodes'][first, 13], 0)  # existing remaining demand is still present

    def test_infeasible_ru_unknown_allocation_and_zero_demand_have_distinct_flags(self):
        state, net, first, cfg = self.state([-40.], count=5)
        gap = client_gap_rows(net, cfg)[0]
        self.assertEqual(net['allocation_results'][0]['ru_tones'], 106)
        self.assertTrue(gap['demand_known']); self.assertFalse(gap['resource_feasible'])
        self.assertIsNone(gap['required_sinr_db'])
        np.testing.assert_array_equal(state['nodes'][first, 18:21], [0, 1, 0])
        empty, _, first, _ = self.state([])
        np.testing.assert_array_equal(empty['nodes'][first, 15:], 0)
        zero, _, first, _ = self.state([], demand=0)
        np.testing.assert_array_equal(zero['nodes'][first, 18:21], [0, 1, 1])
        self.assertTrue(all(np.all(np.isfinite(value)) for value in zero.values()))

    def test_actual_radio_parameters_and_time_share_determine_required_sinr(self):
        cfg = ChannelConfig()
        self.assertEqual(required_sinr(100, 484, 1., cfg, .7), 23)
        self.assertEqual(required_sinr(100, 242, 1., cfg, .7), 37)
        self.assertIsNone(required_sinr(100, 106, 1., cfg, .7))
        self.assertEqual(required_sinr(100, 484, .5, cfg, .7), 37)
        self.assertEqual(required_sinr(100, 484, 1., cfg, .35), 37)
        custom = ChannelConfig(bandwidth_mhz=20, spatial_streams=2, guard_interval_us=3.2)
        self.assertEqual(required_sinr(100, 242, 1., custom, .5), 34)
        with patch.object(radio, 'ACCESS_BANDWIDTH_MHZ', 160), patch.object(radio, 'MAC_EFFICIENCY', .1):
            self.assertEqual(required_sinr(100, 242, 1., custom, .5), 34)

    def test_feature_building_does_not_mutate_physics_and_first_15_fields_are_identical(self):
        settings = config.snapshot()
        legacy = dict(settings, STATE_FEATURE_VERSION=LEGACY_STATE_VERSION)
        state, net, first, cfg = self.state([-60., -70.])
        original = copy.deepcopy(net)
        aps, clients = [(0, 0), (1, 0)], [(7, 1)]
        walls = np.zeros((10, 10))
        before = build_state(walls, walls, aps, clients, [100.], np.full((10, 10), -50.),
                             net, 2, 5, 64, feature_settings=legacy)
        for key in ('map', 'mask', 'adjacency'):
            np.testing.assert_array_equal(state[key], before[key])
        np.testing.assert_array_equal(state['nodes'][:, :15], before['nodes'])
        np.testing.assert_array_equal(net['mesh_adjacency'], original['mesh_adjacency'])
        for key in ('allocation_results', 'client_links', 'network_summary'):
            self.assertEqual(net[key], original[key])

    def test_old_snapshots_default_to_15_dimensions_and_invalid_versions_are_rejected(self):
        self.assertEqual(state_spec({})['node_features'], 15)
        self.assertEqual(state_spec()['node_features'], 58+10*config.MAX_NODES)
        with self.assertRaises(ValueError): state_spec({'STATE_FEATURE_VERSION': 'invalid'})
        bad = dict(config.snapshot(), ACCESS_SINR_GAP_SCALE_DB=0)
        with self.assertRaises(ValueError): state_spec(bad)

    def test_latest_model_filters_feature_version_separately_from_architecture(self):
        with tempfile.TemporaryDirectory() as folder:
            legacy = dict(config.snapshot(), STATE_FEATURE_VERSION=LEGACY_STATE_VERSION)
            legacy['MODEL_ARCHITECTURE'] = model_spec(config.MODEL_MODULE, LEGACY_STATE_VERSION)['architecture']
            old_run = create_run(folder, 'old', 'model.keras', legacy, radio.snapshot())
            (old_run / 'model.keras').touch()
            with self.assertRaises(FileNotFoundError): latest_model(folder)
            metadata = json.loads((old_run / 'config.json').read_text())
            validate_model_snapshot(metadata, require_selected=False)
            with patch.object(config, 'STATE_FEATURE_VERSION', LEGACY_STATE_VERSION):
                self.assertEqual(latest_model(folder), old_run / 'model.keras')
            bad = dict(metadata, state_features={'version': GAP_STATE_VERSION, 'cnn_channels': 9, 'node_features': 21})
            with self.assertRaisesRegex(ValueError, 'versions disagree'):
                validate_model_snapshot(bad, require_selected=False)
