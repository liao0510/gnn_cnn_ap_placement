"""Greedy placement with the same AP mesh and OFDMA model used for training."""
import json
import sys
import numpy as np
import tensorflow as tf
import config
from training_method.Deployment import json_safe
import config_radio as radio
from method.Cal_average_gpu import Cal_db_gpu
from method.Cal_SNR import as_numpy
from method.Graph_visualize import plot_prediction_results
from networks.factory import build_network
from networks.catalog import snapshot_spec
from training_method.State_schema import state_spec
from training_method.Network_policy import build_policy_model, masked_log_probabilities, placement_mask
from training_method.Network_environment import run_network_environment
from training_method.Mesh_constraint import MeshPlacementConstraint, requires_mesh, connectivity_reward_mode
from training_method.Network_state import build_state
from training_method.Load_balance import load_balance_from_settings
from training_method.Sinr_margin import sinr_margin_score, margin_rows
from training_method.AP_context_features import ap_interference_harm
from training_method.Network_reward import (mesh_rssi_map, coverage_score, calculate_reward,
                                            new_ap_connected_to_mesh)
from training_method.Experiment import latest_model, model_snapshot, project_path, validate_model_snapshot

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')


def run_prediction(model_path=None):
    settings = config.snapshot()
    ap_count, client_count = settings['PREDICT_AP_COUNT'], settings['PREDICT_CLIENT_COUNT']
    if any(not isinstance(n, int) or n < 0 for n in (ap_count, client_count)):
        raise ValueError('AP and client counts must be nonnegative integers')
    if settings['MAX_NODES'] < ap_count + client_count:
        raise ValueError('MAX_NODES must fit all APs and clients')
    requested = settings['PREDICT_MODEL_PATH'] if model_path is None else model_path
    model_path = latest_model(settings['MODEL_DIR']) if requested is None else project_path(requested)
    print(f"model_path:{model_path}")
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    saved = model_snapshot(model_path)
    validate_model_snapshot(saved, require_selected=False)
    print(f'Model architecture: {snapshot_spec(saved)["label"]} | {snapshot_spec(saved)["module"]}')
    radio_settings = saved['radio']
    training_settings = saved['training']
    reward_settings = config.reward_settings(training_settings)
    cfg = radio.channel_config(radio_settings)
    map_path = project_path(settings['PREDICT_MAP_PATH'])
    with map_path.open(encoding='utf-8') as stream:
        floorplan = json.load(stream)
    walls = np.asarray(floorplan['wall_map'])
    forbidden = np.asarray(floorplan.get('forbidden', np.zeros_like(walls)))
    if walls.ndim != 2 or forbidden.shape != walls.shape:
        raise ValueError('wall_map and forbidden must be matching 2-D maps')
    valid = (walls == 0) & (forbidden == 0)
    height, width = walls.shape
    if np.count_nonzero(valid) < ap_count + client_count:
        raise ValueError('Not enough distinct free positions for all devices')
    rng = np.random.default_rng(settings['PREDICT_RANDOM_SEED'])
    if settings['PREDICT_RANDOM_SEED'] is not None:
        tf.random.set_seed(settings['PREDICT_RANDOM_SEED'])
    positions = settings['PREDICT_CLIENT_POSITIONS']
    if positions is None:
        ids = rng.choice(np.flatnonzero(valid), size=client_count, replace=False)
        clients = [(int(index % width), int(index // width)) for index in ids]
    else:
        clients = []
        for position in positions:
            if len(position) != 2 or any(int(value) != value for value in position):
                raise ValueError('Positions must use integer (x, y) coordinates')
            x, y = map(int, position)
            if not (0 <= x < width and 0 <= y < height and valid[y, x]):
                raise ValueError(f'Invalid client position: {(x, y)}')
            clients.append((x, y))
        if len(clients) != client_count or len(set(clients)) != client_count:
            raise ValueError('Provide CLIENT_COUNT distinct client positions')
    demands = ([float(settings['PREDICT_CLIENT_DEMAND_MBPS'])] * client_count
               if settings['PREDICT_CLIENT_DEMANDS'] is None
               else [float(value) for value in settings['PREDICT_CLIENT_DEMANDS']])
    if len(demands) != client_count or any(not np.isfinite(value) or value < 0 for value in demands):
        raise ValueError('Provide one finite nonnegative demand per client')
    model = build_network(snapshot=saved)
    model.load_weights(str(model_path))
    policy = build_policy_model(model)
    if settings['PRINT_PREDICTION_MODEL_SUMMARY']:
        model.summary(expand_nested=True)
    simulator = Cal_db_gpu(walls=walls, frequency_ghz=radio_settings['ACCESS_FREQUENCY_GHZ'],
                           tx_power=radio_settings['TX_POWER_DBM'],
                           grid_size=radio_settings['GRID_SIZE_METERS'],
                           ray_steps=training_settings['RSSI_RAY_STEPS'],
                           row_chunk=training_settings['RSSI_ROW_CHUNK'])
    aps, maps, history = [], [], []
    constraint = MeshPlacementConstraint(training_settings, cfg, walls.shape)

    def evaluate():
        return run_network_environment(aps, clients, demands, maps, cfg,
                                       mac_efficiency=radio_settings['MAC_EFFICIENCY'])

    net = evaluate()
    total = mesh_rssi_map(maps, net['in_mesh'], walls.shape)
    threshold = radio_settings['COVERAGE_THRESHOLD_DBM']
    coverage = coverage_score(total, threshold, walls == 0)
    initial_coverage = coverage
    for step in range(ap_count):
        state = build_state(walls, forbidden, aps, clients, demands, total,
                            net, step, ap_count, settings['MAX_NODES'],
                            feature_settings=training_settings,
                            grid_size_meters=radio_settings['GRID_SIZE_METERS'],
                            channel_cfg=cfg, mac_efficiency=radio_settings['MAC_EFFICIENCY'])
        inputs = [state[key][None] for key in ('map', 'nodes', 'adjacency', 'mask')]
        available = constraint.apply(placement_mask(walls, forbidden, aps + clients))
        logits, value = policy(inputs, training=False)
        log_probs = masked_log_probabilities(logits, available[None]).numpy()[0, :, :, 0]
        index = int(np.argmax(log_probs))
        position = (index % width, index // width)
        previous_allocations, previous_coverage = net['allocation_results'], coverage
        previous_in_mesh = net['in_mesh']
        previous_mesh_connectivity = net['mesh_connectivity']
        aps.append(position)
        signal, _ = simulator.calculate_signal_map(position)
        maps.append(as_numpy(signal))
        net = evaluate()
        constraint.record_ap(position, maps[-1], net, simulator, prepare_next=step + 1 < ap_count)
        new_ap_connected = new_ap_connected_to_mesh(net['mesh_adjacency'], previous_in_mesh)
        total = mesh_rssi_map(maps, net['in_mesh'], walls.shape)
        coverage = coverage_score(total, threshold, walls == 0)
        reward, parts = calculate_reward(coverage, previous_coverage, net['allocation_results'],
                                         new_ap_connected, previous_allocations, reward_settings,
                                         channel_cfg=cfg, mac_efficiency=radio_settings['MAC_EFFICIENCY'],
                                         mesh_connectivity=net['mesh_connectivity'],
                                         prev_mesh_connectivity=previous_mesh_connectivity)
        history.append({'step': step + 1, 'position': position, 'coverage': coverage,
                        'mesh_connectivity': net['mesh_connectivity'],
                        'new_ap_connected': new_ap_connected,
                        'mesh_edge_count': len(net['mesh_edges']), 'reward': reward,
                        'reward_parts': parts, 'state_value': float(value.numpy().squeeze()),
                        'action_probability': float(np.exp(log_probs[position[1], position[0]])),
                        'network_summary': dict(net['network_summary'])})
        print(f'AP {step + 1}/{ap_count}: {position}, edges={len(net["mesh_edges"])}, '
              f'coverage={coverage:.1%}, conn={parts["connectivity"]:.0f}, reward={reward:.4f}')
    report = json_safe({'environment_version': saved['environment_version'],
                       'sinr_loss_sum': sum(row['reward_parts']['sinr_loss'] for row in history),
                       'state_features': state_spec(snapshot=saved),
                       'model_architecture': saved['model_architecture'],
                       'model_module': snapshot_spec(saved)['module'],
                       'network_settings': model.network_settings,
                       'network_variant': saved.get('network_variant', 'default'),
                       'model_path': str(model_path), 'map_path': str(map_path),
                       'seed': settings['PREDICT_RANDOM_SEED'], 'training_run_id': saved['run_id'],
                       'ap_positions': aps, 'client_positions': clients, 'client_demands': demands,
                       'initial_coverage': initial_coverage, 'coverage': coverage,
                       'coverage_threshold_dbm': threshold, 'radio_config': radio_settings,
                       'assumptions': {'serving_mesh': 'largest_connected_component',
                                       'require_mesh_connectivity': requires_mesh(training_settings),
                                       'connectivity_reward': connectivity_reward_mode(training_settings),
                                       'mesh_link_metric': cfg.mesh_link_metric, 'access_link_metric': 'SINR',
                                       'mesh_noise_limited': cfg.mesh_interference_weight == 0,
                                       'mesh_interference_weight': cfg.mesh_interference_weight,
                                       'access_interference_weight': cfg.access_interference_weight,
                                       'access_interference_model': radio_settings['ACCESS_INTERFERENCE_MODEL'],
                                       'all_deployed_aps_always_transmit': True,
                                       'interferers_include_nonserving_mesh_aps': True,
                                       'sinr_independent_of_ru_position': True,
                                       'constant_power_spectral_density': True,
                                       'ofdma_scheduler': radio_settings['OFDMA_SCHEDULER'],
                                       'equal_ru_sizes': True, 'demand_reclaims_idle_rus': False},
                       'load_balance': load_balance_from_settings(net['allocation_results'], reward_settings),
                       'load_balance_client_cap': reward_settings['LOAD_BALANCE_CLIENT_CAP'],
                       'load_balance_overload_strength': reward_settings['LOAD_BALANCE_OVERLOAD_STRENGTH'],
                       'load_balance_mode': reward_settings['LOAD_BALANCE_MODE'],
                       'load_balance_resource_kappa': reward_settings['LOAD_BALANCE_RESOURCE_KAPPA'],
                       'load_balance_resource_threshold': reward_settings['LOAD_BALANCE_RESOURCE_THRESHOLD'],
                       'sinr_margin': sinr_margin_score(net['allocation_results'], cfg,
                           radio_settings['MAC_EFFICIENCY'], reward_settings),
                       'client_margin_details': margin_rows(net['allocation_results'], cfg,
                           radio_settings['MAC_EFFICIENCY'], reward_settings),
                       'ap_interference_harm': ap_interference_harm(net, len(aps), cfg),
                       'reward_settings': reward_settings,
                       'history': history, 'network': net})
    output = project_path(settings['PREDICT_OUTPUT_DIR'])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'prediction_results.json').open('w', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    np.savez_compressed(output / 'prediction_maps.npz', walls=walls, forbidden=forbidden,
                        mesh_rssi=total, mesh_adjacency=net['mesh_adjacency'])
    plot_prediction_results(walls, forbidden, total, report, output_dir=output,
                            show=settings['SHOW_PREDICTION_PLOTS'])
    print(f'Results saved to: {output}')
    return report


if __name__ == '__main__':
    run_prediction()
