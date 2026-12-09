"""固定 AP/client 布局：使用與 GNN_CNN_DRL_train 相同的逐步環境計算。"""
import argparse
import json
from pathlib import Path
import numpy as np
import config
import config_radio as radio
from method.Cal_average_gpu import Cal_db_gpu
from method.Cal_SNR import as_numpy
from method.Graph_visualize import plot_prediction_results
from training_method.Load_balance import load_balance_from_settings
from training_method.Network_environment import run_network_environment
from training_method.Network_reward import (mesh_rssi_map, coverage_score,
                                            calculate_reward, new_ap_connected_to_mesh)

# 固定比對案例：LR=0.0003 模型先前保存的預測位置，不在本檔重新推論／訓練。
# 格點座標 (x, y)，從左上 (0, 0) 起算，每格 0.1 m。編號由 AP0 / C0 開始。
TEST_MAP_PATH = 'maps_200_200/map_0004.json'
AP_POSITIONS = [(94, 79), (159, 21), (100, 180), (163, 106), (155, 169)]
CLIENT_POSITIONS = [(149, 171), (89, 80), (157, 104), (102, 176), (173, 18),
                    (26, 72), (158, 28), (97, 190), (184, 126), (96, 79)]
# None：每個 client 使用 config.CLIENT_DEMAND（目前 100 Mbps）。也可填入逐個 demand。
CLIENT_DEMANDS = None
TEST_OUTPUT_DIR = 'test_results/fixed_map0004_case03'
SHOW_PLOTS = True


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray) or hasattr(value, 'get'):
        return json_safe(as_numpy(value).tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def validate_positions(walls, forbidden, positions, label, occupied=()):
    height, width = walls.shape
    used = set(occupied)
    result = []
    for point in positions:
        if len(point) != 2 or any(not np.isfinite(v) or int(v) != v for v in point):
            raise ValueError(f'{label} positions must be integer (x, y) coordinates: {point}')
        x, y = map(int, point)
        if not (0 <= x < width and 0 <= y < height) or walls[y, x] != 0 or forbidden[y, x] != 0:
            raise ValueError(f'Invalid {label} position: {(x, y)}')
        if (x, y) in used:
            raise ValueError(f'Occupied or duplicate {label} position: {(x, y)}')
        used.add((x, y))
        result.append((x, y))
    return result


def load_comparison_project(path, radio_settings):
    """Import simulator coordinates without silently changing training physics."""
    project = json.loads(Path(path).read_text(encoding='utf-8'))
    settings = project.get('settings', {})
    required = dict(power=radio_settings['TX_POWER_DBM'],
                    freq=radio_settings['ACCESS_FREQUENCY_GHZ'] * 1000,
                    band=radio_settings['ACCESS_BANDWIDTH_MHZ'], nf=radio_settings['NOISE_FIGURE_DB'],
                    threshold=radio_settings['COVERAGE_THRESHOLD_DBM'],
                    meshSnrThreshold=radio_settings['MESH_SNR_THRESHOLD_DB'],
                    sinrThreshold=radio_settings['CLIENT_SINR_THRESHOLD_DB'])
    for key, expected in required.items():
        if key in settings and not np.isclose(float(settings[key]), expected, rtol=0, atol=1e-9):
            raise ValueError(f'Project {key}={settings[key]} differs from training radio setting {expected}')
    for material, loss in project.get('materialLoss', {}).items():
        if float(loss) != float(material):
            raise ValueError('Comparison requires default material loss = material ID')
    for ap in project['aps']:
        if not np.isclose(float(ap.get('power', required['power'])), required['power'], rtol=0, atol=1e-9):
            raise ValueError('All comparison AP powers must match config_radio.TX_POWER_DBM')
    aps = [(ap['x'], ap['y']) for ap in project['aps']]
    clients = [(client['x'], client['y']) for client in project['clients']]
    demands = project.get('comparison', {}).get('demands_mbps')
    return project['map'], aps, clients, demands


def main(map_path=None, output_dir=None, show=SHOW_PLOTS, *, ap_positions=None,
         client_positions=None, client_demands=None, project_path=None):
    root = Path(__file__).resolve().parent
    settings, radio_settings = config.snapshot(), radio.snapshot()
    cfg = radio.channel_config(radio_settings)
    if project_path is not None:
        if any(value is not None for value in (map_path, ap_positions, client_positions, client_demands)):
            raise ValueError('Use either project_path or explicit map/positions/demands')
        floorplan, ap_positions, client_positions, client_demands = load_comparison_project(project_path, radio_settings)
        map_label = f'{Path(project_path).resolve()} [embedded map]'
    else:
        selected_map = Path(TEST_MAP_PATH if map_path is None else map_path)
        selected_map = selected_map if selected_map.is_absolute() else root / selected_map
        floorplan = json.loads(selected_map.read_text(encoding='utf-8'))
        map_label = str(selected_map.resolve())
    walls = np.asarray(floorplan['wall_map'])
    forbidden = np.asarray(floorplan.get('forbidden', np.zeros_like(walls)))
    if (walls.ndim != 2 or not walls.size or forbidden.shape != walls.shape
            or not np.all(np.isfinite(walls)) or not np.all(np.isfinite(forbidden))):
        raise ValueError('wall_map and forbidden must be finite, matching 2-D maps')
    clients = validate_positions(walls, forbidden,
                                CLIENT_POSITIONS if client_positions is None else client_positions, 'client')
    target_aps = validate_positions(walls, forbidden,
                                   AP_POSITIONS if ap_positions is None else ap_positions, 'AP', clients)
    requested_demands = CLIENT_DEMANDS if client_demands is None else client_demands
    demands = ([float(settings['CLIENT_DEMAND'])] * len(clients) if requested_demands is None
               else [float(value) for value in requested_demands])
    if len(demands) != len(clients) or any(not np.isfinite(v) or v < 0 for v in demands):
        raise ValueError('Provide one finite nonnegative demand per client')
    # Identical propagation parameters to GNN_CNN_DRL_train.run_training.
    simulator = Cal_db_gpu(walls=walls, frequency_ghz=radio_settings['ACCESS_FREQUENCY_GHZ'],
                           tx_power=radio_settings['TX_POWER_DBM'], grid_size=radio_settings['GRID_SIZE_METERS'],
                           ray_steps=settings['RSSI_RAY_STEPS'], row_chunk=settings['RSSI_ROW_CHUNK'])
    aps, maps, history = [], [], []

    def evaluate():
        return run_network_environment(aps, clients, demands, maps, cfg,
                                       mac_efficiency=radio_settings['MAC_EFFICIENCY'])

    # Same empty-network initialization, then place one AP and reevaluate ALL
    # candidates, interference, associations, MCS and OFDMA allocation each step.
    net = evaluate()
    total_rssi = mesh_rssi_map(maps, net['in_mesh'], walls.shape)
    threshold = radio_settings['COVERAGE_THRESHOLD_DBM']
    coverage = coverage_score(total_rssi, threshold, walls == 0)
    initial_coverage = coverage
    print(f'Map: {map_label}')
    print(f'Fixed layout: {len(target_aps)} APs, {len(clients)} clients | AP-AP {cfg.mesh_link_metric} / AP-client SINR')
    print(f'Radio: {radio_settings["ACCESS_FREQUENCY_GHZ"] * 1000:g} MHz, '
          f'{cfg.bandwidth_mhz} MHz BW, {cfg.noise_figure_db:g} dB NF; '
          f'Mesh {cfg.mesh_link_metric} >= {cfg.mesh_snr_threshold_db:g}, access SINR >= {cfg.client_sinr_threshold_db:g} dB; '
          f'weights Mesh={cfg.mesh_interference_weight:g}, Access={cfg.access_interference_weight:g}')
    for step, position in enumerate(target_aps):
        previous_coverage, previous_allocations, previous_members = coverage, net['allocation_results'], net['in_mesh']
        previous_mesh_connectivity = net['mesh_connectivity']
        aps.append(position)
        signal, _ = simulator.calculate_signal_map(position)
        maps.append(as_numpy(signal))
        net = evaluate()
        total_rssi = mesh_rssi_map(maps, net['in_mesh'], walls.shape)
        coverage = coverage_score(total_rssi, threshold, walls == 0)
        joined = new_ap_connected_to_mesh(net['mesh_adjacency'], previous_members)
        reward, parts = calculate_reward(coverage, previous_coverage, net['allocation_results'], joined,
                                         previous_allocations, config.reward_settings(),
                                         channel_cfg=cfg, mac_efficiency=radio_settings['MAC_EFFICIENCY'],
                                         mesh_connectivity=net['mesh_connectivity'],
                                         prev_mesh_connectivity=previous_mesh_connectivity)
        history.append(dict(step=step + 1, position=position, coverage=coverage,
                            mesh_connectivity=net['mesh_connectivity'], mesh_edge_count=len(net['mesh_edges']),
                            new_ap_connected=joined, reward=reward, reward_parts=parts,
                            network_summary=dict(net['network_summary']),
                            connected_AP=list(net['connected_AP']), connected_AP_SINR=list(net['connected_AP_SINR']),
                            allocation_results=list(net['allocation_results'])))
        print(f'AP{step} pos={position} | coverage={coverage:.2%}, '
              f'satisfaction={net["network_summary"]["mean_satisfaction"]:.2%}, '
              f'mesh={net["mesh_connectivity"]:.2%}, reward={reward:.6f}')
    print(f'\nAP-AP mesh edges (bidirectional {cfg.mesh_link_metric}):')
    mesh_prefix = 'sinr' if cfg.mesh_link_metric == 'SINR' else 'snr'
    for edge in net['mesh_edges']:
        print(f'AP{edge["ap_a"]} <-> AP{edge["ap_b"]}: '
              f'{edge[mesh_prefix+"_a_to_b_db"]:.6f} / {edge[mesh_prefix+"_b_to_a_db"]:.6f} dB')
    print('\nFinal client results:')
    for row in net['allocation_results']:
        label = f'AP{row["ap"]}' if row['ap'] >= 0 else 'Unassociated'
        def number(value):
            return '-' if value is None else f'{value:.6f}'
        print(f'C{row["client"]} {clients[row["client"]]} -> {label} | '
              f'RSSI={number(row["rssi_dbm"])} dBm, SINR={number(row["sinr_db"])} dB, '
              f'I={number(row["interference_dbm"])} dBm, N={number(row["noise_dbm"])} dBm | '
              f'MCS={row["mcs"]}, RU={row["ru_tones"]}, '
              f'T={row["throughput_mbps"]:.6f}/{row["demand_mbps"]:g} Mbps, '
              f'achievement={row["satisfaction_ratio"]:.2%}')
    report = json_safe(dict(environment_version=settings['ENVIRONMENT_VERSION'],
        evaluation_mode='fixed_layout_training_environment', map_path=map_label,
        comparison_project=str(project_path) if project_path is not None else None,
        ap_positions=aps, client_positions=clients, client_demands=demands,
        initial_coverage=initial_coverage, coverage=coverage, coverage_threshold_dbm=threshold,
        load_balance=load_balance_from_settings(net['allocation_results'], settings),
        load_balance_client_cap=settings['LOAD_BALANCE_CLIENT_CAP'],
        load_balance_overload_strength=settings.get('LOAD_BALANCE_OVERLOAD_STRENGTH'),
        load_balance_mode=settings.get('LOAD_BALANCE_MODE', 'client_count'),
        load_balance_resource_kappa=settings.get('LOAD_BALANCE_RESOURCE_KAPPA', .4),
        load_balance_resource_threshold=settings.get('LOAD_BALANCE_RESOURCE_THRESHOLD', 1.),
        radio_config=radio_settings, history=history, network=net))
    output_dir = Path(TEST_OUTPUT_DIR if output_dir is None else output_dir)
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'test_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(output_dir / 'test_maps.npz', walls=walls, forbidden=forbidden,
                        mesh_rssi=total_rssi, mesh_adjacency=net['mesh_adjacency'])
    plot_prediction_results(walls, forbidden, total_rssi, report, output_dir=output_dir, show=show)
    summary = net['network_summary']
    print(f'\nCoverage={coverage:.6%}; throughput satisfaction={summary["mean_satisfaction"]:.6%}; '
          f'mesh={net["mesh_connectivity"]:.6%}; clients meeting demand={summary["demand_met_ratio"]:.6%}')
    print(f'Results saved to: {output_dir.resolve()}')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--map', dest='map_path', help='Floorplan JSON; positions are configured above')
    group.add_argument('--project', dest='project_path', help='Simulator project JSON with fixed map/APs/clients')
    parser.add_argument('--output', dest='output_dir', help='Directory for JSON, NPZ and generated plots')
    parser.add_argument('--no-show', action='store_true', help='Save figures without opening windows')
    args = parser.parse_args()
    main(map_path=args.map_path, project_path=args.project_path, output_dir=args.output_dir,
         show=SHOW_PLOTS and not args.no_show)
