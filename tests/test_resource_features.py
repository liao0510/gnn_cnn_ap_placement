"""Resource pressure matches the real allocator and reaches every baseline."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import config
from config_radio import ChannelConfig
from method.Cal_throughput_allocation import equal_ru_resource, allocate_throughput
from training_method.Network_environment import run_network_environment
from training_method.Network_state import build_state
from training_method.State_schema import state_spec
from training_method.Resource_features import RESOURCE_FIELDS
from training_method.Interference_features import interference_core, interference_slots
from networks.factory import build_network
from networks.common.resource_inputs import PatchAverages, PatchEntityGraph


def scenario(count=2, powers=(-50.,), demands=None, version='resource_pressure_v7'):
    walls = np.zeros((9, 11), np.float32)
    clients = [(2+i % 8, 2+i//8) for i in range(count)]
    aps = [(i, 0) for i in range(len(powers))]
    demands = [100.]*count if demands is None else demands
    cfg = ChannelConfig()
    net = run_network_environment(aps, clients, demands,
        [np.full(walls.shape, p) for p in powers], cfg)
    settings = dict(config.snapshot(), MAX_NODES=16, STATE_FEATURE_VERSION=version)
    state = build_state(walls, walls, aps, clients, demands, np.full(walls.shape, -50.),
        net, len(aps), 5, 16, feature_settings=settings, channel_cfg=cfg)
    return state, net, settings, (walls, aps, clients, demands, cfg)


class ResourceFeatureTests(unittest.TestCase):
    def test_one_more_client_changes_484_to_242_and_required_sinr_23_to_37(self):
        state, net, _, _ = scenario()
        n = state['nodes']
        self.assertEqual(net['ap_resources'][0]['ru_tones'], 484)
        self.assertAlmostEqual(n[0, 36], .2)
        self.assertAlmostEqual(n[0, 37], 234/980)
        self.assertAlmostEqual(n[1, 29]*40, 23., places=5)
        self.assertAlmostEqual(n[1, 45]*40, 37., places=5)
        self.assertEqual(n[1, 47], 1.)
        self.assertEqual(n[1, 48], 1.)
        self.assertAlmostEqual(n[1, 46]*40, net['allocation_results'][0]['sinr_db']-37, places=5)
        self.assertAlmostEqual(n[0, 57], .5)

    def test_fifth_client_resource_ceiling_is_not_an_infinite_sinr_requirement(self):
        state, net, _, _ = scenario(4)
        n = state['nodes']
        self.assertEqual(net['ap_resources'][0]['ru_tones'], 242)
        self.assertAlmostEqual(n[0, 37], 102/980)
        self.assertEqual(n[0, 43], 1.)
        self.assertEqual(n[0, 42], 0.)
        np.testing.assert_array_equal(n[1:5, 47], 1.)
        np.testing.assert_array_equal(n[1:5, 48], 0.)
        np.testing.assert_array_equal(n[1:5, 45:47], 0.)
        np.testing.assert_allclose(n[1:5, 53], 1-43.75/100, atol=1e-6)
        self.assertTrue(all(np.all(np.isfinite(x)) for x in state.values()))

    def test_scheduler_lookup_round_robin_heterogeneous_and_zero_demands(self):
        cfg = ChannelConfig()
        for count in (0, 1, 2, 3, 4, 5, 9, 17, 38, 80):
            _, resources = allocate_throughput([100.]*count, [0]*count, [40.]*count, 1, cfg)
            tones, slots, concurrent, duty = equal_ru_resource(count, 80)
            r = resources[0]
            self.assertEqual((tones, slots, concurrent, duty),
                (r['ru_tones'], r['available_ru_slots'], r['concurrent_clients'], r['client_time_fraction']))
        state, net, _, _ = scenario(3, demands=[0., 20., 100.])
        self.assertEqual(net['ap_resources'][0]['ru_tones'], 484)
        self.assertAlmostEqual(state['nodes'][0, 36], .2)
        self.assertEqual(state['nodes'][1, 47], 0.)  # no active resource consumed
        self.assertLess(state['nodes'][2, 45], state['nodes'][3, 45])

    def test_unknown_unserved_empty_populations_and_no_interference_are_explicit(self):
        for kwargs in (dict(powers=()), dict(count=0), dict(powers=(-120.,)), dict(demands=[0., 0.])):
            state, _, _, _ = scenario(**kwargs)
            self.assertTrue(all(np.all(np.isfinite(x)) for x in state.values()))
        state, net, _, _ = scenario(powers=(-120.,))
        self.assertEqual(net['connected_AP'], [-1, -1])
        np.testing.assert_array_equal(state['nodes'][1:3, 45:54], 0.)
        state, _, _, _ = scenario()
        np.testing.assert_allclose(state['nodes'][1:3, 54], 0., atol=1e-7)
        state, _, _, _ = scenario(powers=(-40., -60.))
        self.assertTrue(np.all(state['nodes'][2:4, 54] > 0))

    def test_exact_and_density_maps_follow_coordinates_without_mutating_physics(self):
        state, net, settings, (walls, aps, clients, demands, cfg) = scenario(powers=(-40., -60.))
        before = copy.deepcopy(net)
        old_settings = dict(settings, STATE_FEATURE_VERSION='interference_pairs_v6')
        old = build_state(walls, walls, aps, clients, demands, np.full(walls.shape, -50.),
            net, len(aps), 5, 16, feature_settings=old_settings, channel_cfg=cfg)
        np.testing.assert_array_equal(state['map'][..., :9], old['map'])
        np.testing.assert_array_equal(state['nodes'][..., :36], old['nodes'][..., :36])
        np.testing.assert_array_equal(state['nodes'][..., 58:], old['nodes'][..., 36:])
        np.testing.assert_array_equal(state['adjacency'], old['adjacency'])
        for key in ('allocation_results', 'client_links', 'ap_resources', 'mesh_edges'):
            self.assertEqual(net[key], before[key])
        self.assertEqual(config.reward_settings(settings), config.reward_settings(old_settings))
        for client, (x, y) in enumerate(clients):
            node = state['nodes'][len(aps)+client]
            np.testing.assert_allclose(state['map'][y, x, 9:14], [node[18], node[30], node[19], node[20], node[54]])
        self.assertGreater(state['map'][2, 2, 21], state['map'][8, 10, 21])
        self.assertEqual(state['map'][8, 10, 9], 0.)
        self.assertEqual(len(RESOURCE_FIELDS), 22)
        self.assertEqual(state_spec(settings)['cnn_channels'], 25)
        self.assertEqual(state_spec(settings)['node_features'], 58+settings['MAX_NODES']*10)
        self.assertEqual(interference_core(698), 58)
        self.assertEqual(interference_slots(698), 64)
        self.assertEqual(interference_core(676), 36)

    def test_patch_boundary_averages_and_entity_links_match_exact_cells(self):
        raster = np.ones((1, 17, 19, 25), np.float32)
        patch = PatchAverages(16)(raster)
        np.testing.assert_array_equal(patch, 1.)
        self.assertEqual(tuple(patch.shape), (1, 2, 2, 25))
        nodes = np.zeros((1, 2, 58), np.float32)
        nodes[0, 0, 2:4] = [1., 1.]
        _, a, mask = PatchEntityGraph(16)([np.ones((1, 2, 3), np.float32),
            np.ones((1, 2, 2, 3), np.float32), nodes, np.eye(2, dtype=np.float32)[None],
            np.array([[1., 0.]], np.float32), raster])
        self.assertGreater(a[0, 0, 5], 0.)  # entity 0 -> bottom-right patch
        self.assertEqual(a[0, 0, 2], 0.)
        np.testing.assert_array_equal(a[0, 1], 0.)
        np.testing.assert_array_equal(mask, [[1, 0, 1, 1, 1, 1]])

    def test_cnn_gnn_transformer_actually_use_map_node_and_adjacency_inputs(self):
        state, _, _, _ = scenario(powers=(-40., -60.))
        x = [state[key][None] for key in ('map', 'nodes', 'adjacency', 'mask')]
        for module in ('networks.cnn_network.network', 'networks.gnn_network.network',
                       'networks.transformer_network.network'):
            with self.subTest(module=module):
                tf.keras.utils.set_random_seed(19)
                with patch.multiple(config, MAX_NODES=16, STATE_FEATURE_VERSION='resource_pressure_v7'):
                    model = build_network(model_module=module)
                baseline = model(x, training=False)
                for source in range(3):
                    y = [v.copy() for v in x]
                    if source == 0:
                        y[0][0, 4:8, 4:9, 9:25] += .7
                    elif source == 1:
                        y[1][0, :4, 36:58] += .7
                    else:
                        y[2][0, 0, 1] = y[2][0, 1, 0] = 0.
                    changed = model(y, training=False)
                    self.assertTrue(any(np.max(np.abs(a-b)) > 1e-8 for a, b in zip(baseline, changed)), source)
                y = [v.copy() for v in x]
                y[1][0, 4:] = 100.
                y[2][0, 4:, :] = y[2][0, :, 4:] = 100.
                for a, b in zip(baseline, model(y, training=False)):
                    np.testing.assert_allclose(a, b, atol=1e-6)
                tf.keras.backend.clear_session()


if __name__ == '__main__':
    unittest.main()
