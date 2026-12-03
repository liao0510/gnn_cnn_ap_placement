"""Observed resource pressure: one extra active client, NOT a trial AP action.

Hold current SINRs/associations fixed and use the real scheduler/MCS table.
Unknown and physically impossible targets have separate flags, never infinity.
"""
import numpy as np
from method.Cal_throughput_allocation import equal_ru_resource
from method.Cal_link_capacity import RU_DATA_SUBCARRIERS, MCS_TABLE, calculate_link_capacity
from training_method.Client_gap_features import required_sinr
from method.Cal_SNR import calculate_noise_dbm

RESOURCE_STATE_VERSION = 'resource_pressure_v7'
RESOURCE_CORE_FEATURES = 58
RESOURCE_CNN_CHANNELS = 25
RESOURCE_FIELDS = (
    'ap_active_count', 'ap_next_ru_share', 'ap_next_time_share', 'ap_next_resource_known',
    'ap_next_max_rate', 'ap_next_min_margin', 'ap_next_margin_known',
    'ap_next_infeasible_fraction', 'ap_ru_share_drop', 'client_next_required_sinr',
    'client_next_margin', 'client_next_resource_known', 'client_next_feasible',
    'client_next_sinr_gap', 'client_next_ru_share', 'client_next_time_share',
    'client_current_rate_ceiling_gap', 'client_next_rate_ceiling_gap',
    'client_interference_recoverable', 'client_serving_snr', 'client_interference_loss',
    'ap_next_rate_loss_fraction')


def populate_resources(nodes, network, cfg, efficiency, settings, ap_count):
    full = network.get('full_channel_data_subcarriers', 980)
    margin_scale = settings['SINR_MARGIN_FEATURE_SCALE_DB']
    gap_scale = settings['DEMAND_SINR_GAP_SCALE_DB']
    reference = network['rate_reference_mbps']
    noise = calculate_noise_dbm(cfg)

    def rate(sinr, tones, duty):
        return calculate_link_capacity(sinr, efficiency, ru_tones=tones,
            bandwidth_mhz=cfg.bandwidth_mhz, spatial_streams=cfg.spatial_streams,
            guard_interval_us=cfg.guard_interval_us)['link_capacity_mbps'] * duty

    peak = max(float(row[3]) for row in MCS_TABLE)
    rows = network['allocation_results']
    for ap, resource in enumerate(network['ap_resources']):
        active = resource['active_clients']
        tones, _, _, duty = equal_ru_resource(len(active)+1, cfg.bandwidth_mhz)
        share = RU_DATA_SUBCARRIERS[tones] / full
        maximum = rate(peak, tones, duty)
        current_max = rate(peak, resource['ru_tones'], resource['client_time_fraction']) if active else 0.
        margins, infeasible = [], 0
        for client in active:
            row = rows[client]
            demand, sinr = row['demand_mbps'], row['sinr_db']
            needed = required_sinr(demand, tones, duty, cfg, efficiency)
            known = needed is not None
            margin = (sinr-needed)/margin_scale if known else 0.
            nodes[ap_count+client, 45:54] = [needed/margin_scale if known else 0.,
                margin, 1., float(known), min(max(-margin*margin_scale/gap_scale, 0.), 1.),
                share, duty, max(1-current_max/demand, 0.), max(1-maximum/demand, 0.)]
            if known:
                margins.append(margin)
            else:
                infeasible += 1
        nodes[ap, 36:45] = [len(active)/settings['AP_CLIENT_COUNT_SCALE'], share, duty, 1.,
            maximum/reference, min(margins) if margins else 0., float(bool(margins)),
            infeasible/len(active) if active else 0., max(nodes[ap, 11]-share, 0.)]
        nodes[ap, 57] = max(1-maximum/current_max, 0.) if current_max else 0.
    for client, row in enumerate(rows):
        if row['ap'] < 0:
            continue
        link = network['client_links'][client]['links'][row['ap']]
        snr = link['rssi_dbm']-noise
        nodes[ap_count+client, 55:57] = [snr/margin_scale,
            max(snr-row['sinr_db'], 0.)/settings['INTERFERENCE_LOSS_SCALE_DB']]
        if row['demand_mbps'] > 0 and row['ru_tones'] > 0:
            no_i = min(row['demand_mbps'], rate(snr, row['ru_tones'], row['time_fraction']))
            nodes[ap_count+client, 54] = max(no_i-row['throughput_mbps'], 0.)/row['demand_mbps']


def resource_raster(base, nodes, ap_positions, clients, grid_size, settings, density_fn):
    """Exact cells plus fixed-scale Gaussian summaries; no propagation estimate."""
    extra = np.zeros(base.shape[:2]+(16,), np.float32)
    deficits, pressures = [], []
    offset = len(ap_positions)
    for client, (x, y) in enumerate(clients):
        n = nodes[offset+client]
        extra[y, x, :5] += [n[18], n[30], n[19], n[20], n[54]]
        deficits.append(float(n[18]))
    for ap, (x, y) in enumerate(ap_positions):
        n = nodes[ap]
        extra[y, x, 5:12] += [n[36], n[11], n[37], n[43], n[41], n[42], n[57]]
        pressures.append(max(float(n[43]), min(max(-float(n[41]), 0.), 1.)))
    density_settings = dict(settings, CLIENT_DENSITY_REFERENCE_MBPS=1.)
    extra[..., 12:14] = np.stack(density_fn(base.shape[:2], clients, deficits, grid_size, density_settings), -1)
    extra[..., 14:16] = np.stack(density_fn(base.shape[:2], ap_positions, pressures, grid_size, density_settings), -1)
    return np.concatenate([base, extra], -1)
