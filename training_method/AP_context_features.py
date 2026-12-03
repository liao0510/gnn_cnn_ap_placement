"""Load, receiver-specific interference harm and physical AP geometry (v4/v5)."""
import numpy as np
from method.Cal_SNR import calculate_noise_dbm
from training_method.Sinr_margin import margin_rows

MARGIN_STATE_VERSION = 'sinr_margin_v4'
MARGIN_RELATION_STATE_VERSION = 'link_margin_v5'
MARGIN_NODE_FEATURES = 35
# 0..20 retain exactly the v2 semantics.
AP_CLIENT_COUNT = 21
AP_POSITIVE_CLIENT_COUNT = 22
AP_OUTGOING_MEAN_LOSS = 23
AP_OUTGOING_MAX_LOSS = 24
AP_MIN_MARGIN = 25
AP_MARGIN_KNOWN = 26
AP_NEAREST_DISTANCE = 27
AP_NEIGHBOR_KNOWN = 28
CLIENT_REQUIRED_SINR = 29
CLIENT_SIGNED_MARGIN = 30
CLIENT_MARGIN_KNOWN = 31
AP_INFEASIBLE_FRACTION = 32
PHYSICAL_XY = slice(33, 35)

FEATURE_SCALES = ('AP_CLIENT_COUNT_SCALE', 'AP_DISTANCE_SCALE_METERS',
                  'INTERFERENCE_LOSS_SCALE_DB', 'SINR_MARGIN_FEATURE_SCALE_DB')


def ap_interference_harm(network, ap_count, cfg):
    """Fixed serving AP, fixed RU: SINR gain if JUST AP i's interference vanished.

    Mean/max run over all positive-demand clients served by OTHER APs; zeros
    count. Never re-associate/re-schedule. Idle/non-mesh APs may cause harm.
    Sum linear powers separately, avoiding cancellation next to strong signals.
    """
    losses = [[] for _ in range(ap_count)]
    noise = 10. ** (calculate_noise_dbm(cfg) / 10.)
    for allocation, inspected in zip(network['allocation_results'], network['client_links']):
        serving = allocation['ap']
        if serving < 0 or allocation['demand_mbps'] <= 0:
            continue
        powers = np.zeros(ap_count, dtype=np.float64)
        for link in inspected['links']:
            rssi = link['rssi_dbm']
            if rssi is not None and np.isfinite(rssi):
                powers[link['ap']] = 10. ** (rssi / 10.)
        indices = np.arange(ap_count)
        other = indices != serving
        powers *= cfg.access_interference_weight
        total = noise + powers[other].sum()
        for ap in indices[other]:
            without = noise + powers[other & (indices != ap)].sum()
            losses[ap].append(max(0., float(10. * np.log10(total / without))))
    return [dict(mean_loss_db=float(np.mean(values)) if values else 0.,
                 max_loss_db=max(values) if values else 0., victim_count=len(values))
            for values in losses]


def populate_context(nodes, ap_positions, client_positions, network, cfg, efficiency,
                     settings, grid_size):
    """Populate new slots only; keep RF, allocation and Mesh adjacency unchanged."""
    count_scale, distance_scale, interference_scale, margin_scale = (
        settings[key] for key in FEATURE_SCALES)
    allocations = network['allocation_results']
    margins = margin_rows(allocations, cfg, efficiency, settings)
    harm = ap_interference_harm(network, len(ap_positions), cfg)
    positions = list(ap_positions) + list(client_positions)
    if positions:
        nodes[:len(positions), PHYSICAL_XY] = np.asarray(positions) * grid_size / distance_scale
    for ap, position in enumerate(ap_positions):
        members = [c for c, row in enumerate(allocations) if row['ap'] == ap]
        active = [c for c in members if allocations[c]['demand_mbps'] > 0]
        known = [margins[c]['sinr_margin_db'] for c in active if margins[c]['margin_known']]
        nodes[ap, AP_CLIENT_COUNT] = len(members) / count_scale
        nodes[ap, AP_POSITIVE_CLIENT_COUNT] = len(active) / count_scale
        nodes[ap, AP_OUTGOING_MEAN_LOSS] = harm[ap]['mean_loss_db'] / interference_scale
        nodes[ap, AP_OUTGOING_MAX_LOSS] = harm[ap]['max_loss_db'] / interference_scale
        if known:
            nodes[ap, AP_MIN_MARGIN] = min(known) / margin_scale
            nodes[ap, AP_MARGIN_KNOWN] = 1.
        if active:
            nodes[ap, AP_INFEASIBLE_FRACTION] = sum(not margins[c]['resource_feasible'] for c in active) / len(active)
        neighbors = [np.linalg.norm(np.asarray(position) - other) * grid_size
                     for i, other in enumerate(ap_positions) if i != ap]
        if neighbors:
            nodes[ap, AP_NEAREST_DISTANCE] = min(neighbors) / distance_scale
            nodes[ap, AP_NEIGHBOR_KNOWN] = 1.
    for client, row in enumerate(margins):
        index = len(ap_positions) + client
        if row['margin_known']:
            nodes[index, CLIENT_REQUIRED_SINR] = row['required_sinr_db'] / margin_scale
            nodes[index, CLIENT_SIGNED_MARGIN] = row['sinr_margin_db'] / margin_scale
            nodes[index, CLIENT_MARGIN_KNOWN] = 1.
