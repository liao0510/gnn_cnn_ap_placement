"""Weighted placement gains, including largest-component Mesh ratio gains."""
import numpy as np
import config
import config_radio as radio
from method.Cal_SNR import as_numpy
from training_method.Load_balance import load_balance_from_settings
from training_method.Sinr_margin import sinr_margin_score, margin_parameters
from training_method.Sinr_loss import placement_sinr_loss, loss_parameters
from training_method.Mesh_constraint import connectivity_reward_weight, connectivity_reward_mode


def new_ap_connected_to_mesh(mesh_adjacency, previous_in_mesh):
    """Whether the AP starts a mesh or links to the mesh BEFORE placement.

    The first AP is a valid one-node mesh. Hard-Mesh and ratio-objective runs use
    this only as a diagnostic; historical soft-Mesh snapshots retain their bonus.
    Later APs must link to the previous serving mesh. Linking only to an isolated
    group earns none, even if that group becomes the new largest component.
    """
    adjacency = np.asarray(mesh_adjacency)
    members = np.asarray(previous_in_mesh, dtype=bool)
    count = len(members) + 1
    if members.ndim != 1 or adjacency.shape != (count, count):
        raise ValueError('Provide the new adjacency and the previous AP mesh membership')
    if count == 1:
        return True
    return bool(np.any((adjacency[-1, :-1] > 0) & members))


def calculate_reward(coverage, prev_coverage, allocation_results, new_ap_connected,
                     prev_allocation_results, reward_settings=None, *, channel_cfg=None, mac_efficiency=None,
                     mesh_connectivity=None, prev_mesh_connectivity=None):
    if not isinstance(new_ap_connected, (bool, np.bool_)):
        raise ValueError('new_ap_connected must be a boolean, not a mesh connectivity ratio')
    settings = config.reward_settings(reward_settings)
    _, loss_weight = loss_parameters(settings)
    if settings['COVERAGE_GAIN_SCALE'] <= 0 or settings['THROUGHPUT_GAIN_SCALE'] <= 0:
        raise ValueError('Reward gain scales must be positive')
    coverage_gain = float(coverage - prev_coverage)
    satisfaction = np.mean([r['satisfaction_ratio'] for r in allocation_results]) if allocation_results else 0.0
    previous = np.mean([r['satisfaction_ratio'] for r in prev_allocation_results]) if prev_allocation_results else 0.0
    throughput_gain = float(satisfaction - previous)
    cov = float(np.clip(coverage_gain / settings['COVERAGE_GAIN_SCALE'], -1, 1))
    thr = float(np.clip(throughput_gain / settings['THROUGHPUT_GAIN_SCALE'], -1, 1))
    conn = float(new_ap_connected)
    conn_weight = connectivity_reward_weight(settings)
    ratio_mode = connectivity_reward_mode(settings) == 'largest_component_ratio_gain'
    mesh_gain = 0.0
    if mesh_connectivity is not None or prev_mesh_connectivity is not None or (ratio_mode and conn_weight):
        for value in (mesh_connectivity, prev_mesh_connectivity):
            if value is None or not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError('Provide current and previous Mesh connectivity ratios in [0, 1]')
        mesh_gain = float(mesh_connectivity - prev_mesh_connectivity)
    conn_reward = conn_weight * (mesh_gain if ratio_mode else conn)
    weight = float(settings['LOAD_BALANCE_REWARD_WEIGHT'])
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('LOAD_BALANCE_REWARD_WEIGHT must be finite and nonnegative')
    # Record the actual metric even in a zero-weight ablation. Historical
    # three-objective callers could pass only satisfaction ratios.
    def balance_for(rows):
        if not weight and any('ap' not in row or 'demand_mbps' not in row for row in rows):
            return 0.0
        return load_balance_from_settings(rows, settings)
    balance = balance_for(allocation_results)
    previous_balance = balance_for(prev_allocation_results)
    balance_gain = balance - previous_balance
    margin_parameters(settings)
    margin_weight = float(settings['SINR_MARGIN_REWARD_WEIGHT'])
    if not np.isfinite(margin_weight) or margin_weight < 0:
        raise ValueError('SINR_MARGIN_REWARD_WEIGHT must be finite and nonnegative')
    def margin_for(rows):
        required = ('ap', 'demand_mbps', 'ru_tones', 'time_fraction', 'sinr_db')
        if not margin_weight and any(any(key not in row for key in required) for row in rows):
            return 0.0  # Historical synthetic callers lack physical allocations.
        return sinr_margin_score(rows, channel_cfg, mac_efficiency, settings)
    margin = margin_for(allocation_results)
    margin_gain = margin - margin_for(prev_allocation_results)
    required_loss = ('ap', 'demand_mbps', 'sinr_db')
    complete_loss = all(all(key in row for key in required_loss)
                        for rows in (allocation_results, prev_allocation_results) for row in rows)
    loss = (placement_sinr_loss(prev_allocation_results, allocation_results, settings)
            if loss_weight or complete_loss else
            dict(sinr_loss=0.0, protected_clients=0, disconnected_clients=0, clients=[]))
    reward = (settings['COVERAGE_REWARD_WEIGHT'] * cov
              + settings['THROUGHPUT_REWARD_WEIGHT'] * thr
              + conn_reward
              + weight * balance_gain + margin_weight * margin_gain
              - loss_weight * loss['sinr_loss'])
    return float(reward), {'coverage': cov, 'coverage_gain': coverage_gain,
                           'throughput': thr, 'throughput_gain': throughput_gain,
                           'connectivity': conn, 'mesh_connectivity': mesh_connectivity,
                           'mesh_connectivity_gain': mesh_gain, 'connectivity_reward': conn_reward,
                           'load_balance': balance_gain,
                           'load_balance_score': balance, 'sinr_margin': margin_gain,
                           'sinr_margin_score': margin,
                           'sinr_loss': loss['sinr_loss'],
                           'sinr_loss_reward': -loss_weight * loss['sinr_loss'],
                           'sinr_loss_protected_clients': loss['protected_clients'],
                           'sinr_loss_disconnected_clients': loss['disconnected_clients'],
                           'sinr_loss_details': loss['clients']}


def mesh_rssi_map(rssi_maps, in_mesh, shape=None):
    if len(rssi_maps) != len(in_mesh):
        raise ValueError('RSSI maps and mesh membership must align')
    if shape is None:
        if not rssi_maps:
            raise ValueError('Provide a map shape before any AP is placed')
        shape = rssi_maps[0].shape
    total = np.full(shape, -np.inf, dtype=np.float32)
    for signal, member in zip(rssi_maps, in_mesh):
        if member:
            total = np.fmax(total, as_numpy(signal))
    return total


def coverage_score(total_rssi, threshold=None, valid_mask=None):
    threshold = radio.COVERAGE_THRESHOLD_DBM if threshold is None else threshold
    values = as_numpy(total_rssi)
    valid = np.ones(values.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != values.shape:
        raise ValueError('Coverage mask must match RSSI map shape')
    return float(np.mean(np.isfinite(values[valid]) & (values[valid] >= threshold))) if np.any(valid) else 0.0
