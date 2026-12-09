"""Fixed-layout driver regressions; production radio/environment code is shared."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import config
import config_radio as radio
from training_method.Network_environment import run_network_environment

SPEC = importlib.util.spec_from_file_location('fixed_layout_demo', Path(__file__).resolve().parents[1] / 'test.py')
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


class FixedLayoutTests(unittest.TestCase):
    def setUp(self):
        # This fixture checks full interference, independent of live sweeps.
        patcher = patch.object(radio, 'ACCESS_INTERFERENCE_WEIGHT', 1.)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_adding_AP_recomputes_existing_clients_and_matches_full_environment(self):
        calls = []

        class Propagation:
            def __init__(self, **kwargs):
                calls.append(kwargs)

            def calculate_signal_map(self, position):
                # Strong SNR throughout; extra interferers eventually break access SINR.
                signal = [-60., -70., -65.][position[0]]
                return np.full((1, 8), signal), signal

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            floorplan = root / 'map.json'
            floorplan.write_text(json.dumps({'wall_map': [[0] * 8]}))
            with patch.object(demo, 'Cal_db_gpu', Propagation), patch.object(demo, 'plot_prediction_results') as plot:
                with contextlib.redirect_stdout(io.StringIO()):
                    report = demo.main(floorplan, root / 'output', False,
                                       ap_positions=[(0, 0), (1, 0), (2, 0)],
                                       client_positions=[(7, 0)], client_demands=[100.])
            history = report['history']
            self.assertEqual([step['connected_AP'] for step in history], [[0], [0], [-1]])
            self.assertAlmostEqual(history[1]['connected_AP_SINR'][0], 9.931224935390683)
            self.assertLess(history[1]['reward_parts']['throughput_gain'], 0)
            self.assertEqual(history[0]['reward_parts']['connectivity'], 1)
            self.assertEqual(report['network']['allocation_results'][0]['throughput_mbps'], 0)
            expected = run_network_environment([(0, 0), (1, 0), (2, 0)], [(7, 0)], [100.],
                                              [np.full((1, 8), value) for value in [-60., -70., -65.]],
                                              radio.channel_config(), mac_efficiency=radio.MAC_EFFICIENCY)
            self.assertEqual(report['network'], demo.json_safe(expected))
            self.assertEqual(report['load_balance'], history[-1]['reward_parts']['load_balance_score'])
            self.assertEqual(report['load_balance_client_cap'], config.LOAD_BALANCE_CLIENT_CAP)
            self.assertEqual(report['load_balance_overload_strength'], config.LOAD_BALANCE_OVERLOAD_STRENGTH)
            self.assertEqual(json.loads((root / 'output/test_results.json').read_text())['network'], report['network'])
            self.assertTrue((root / 'output/test_maps.npz').is_file())
            plot.assert_called_once()
        self.assertEqual(calls[0]['frequency_ghz'], radio.ACCESS_FREQUENCY_GHZ)
        self.assertEqual(calls[0]['grid_size'], radio.GRID_SIZE_METERS)
        self.assertEqual(calls[0]['tx_power'], radio.TX_POWER_DBM)
        self.assertEqual(calls[0]['ray_steps'], config.RSSI_RAY_STEPS)
        self.assertEqual(calls[0]['row_chunk'], config.RSSI_ROW_CHUNK)

    def test_positions_reject_walls_forbidden_overlap_and_noninteger_coordinates(self):
        walls = np.zeros((4, 4)); walls[1, 1] = 6
        forbidden = np.zeros_like(walls); forbidden[2, 2] = 1
        for point in [(1, 1), (2, 2), (4, 0), (0.5, 0), (-1, 0), (float('nan'), 0)]:
            with self.assertRaises(ValueError):
                demo.validate_positions(walls, forbidden, [point], 'AP')
        with self.assertRaises(ValueError):
            demo.validate_positions(walls, forbidden, [(0, 0)], 'AP', [(0, 0)])

    def test_simulator_project_rejects_radio_or_material_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'project.json'
            project = dict(map={'wall_map': [[0] * 8]}, aps=[dict(x=0, y=0, power=20)],
                           clients=[dict(x=7, y=0)], settings={'freq': '5210'}, materialLoss={'6': 6})
            path.write_text(json.dumps(project))
            self.assertEqual(demo.load_comparison_project(path, radio.snapshot())[1], [(0, 0)])
            project['settings']['freq'] = '5000'; path.write_text(json.dumps(project))
            with self.assertRaisesRegex(ValueError, 'differs from training'):
                demo.load_comparison_project(path, radio.snapshot())
            project['settings']['freq'] = '5210'; project['materialLoss']['6'] = 3
            path.write_text(json.dumps(project))
            with self.assertRaisesRegex(ValueError, 'material loss'):
                demo.load_comparison_project(path, radio.snapshot())


if __name__ == '__main__':
    unittest.main()
