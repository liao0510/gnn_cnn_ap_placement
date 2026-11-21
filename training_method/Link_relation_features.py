"""Pack observed AP-client links inside nodes; retain the four-input PPO API."""
import math
import numpy as np
from method.Cal_link_capacity import calculate_link_capacity

CORE_NODE_FEATURES = 21
RELATION_FEATURES = 8
RELATION_STATE_VERSION = 'link_relation_v3'


def pack_link_relations(nodes, network, ap_count, slots, normalizer, cfg,
                        access_gap_scale, mac_efficiency, core_width=CORE_NODE_FEATURES):
    """Both directions describe the SAME AP->client downlink, not uplink SINR.

    [known, RSSI, SINR, signed access margin, in_mesh, eligible, serving,
     full-band capacity]. Unknown links and padded slots are exactly zero.
    No hypothetical RU or future AP is evaluated. Existing failed links remain.
    """
    if len(nodes) > slots or nodes.shape[1] != core_width + slots*RELATION_FEATURES:
        raise ValueError('State node shape does not fit the saved link-relation slots')
    pairs = nodes[:, core_width:].reshape(len(nodes), slots, RELATION_FEATURES)
    for allocation, inspected in zip(network['allocation_results'], network['client_links']):
        client_node = ap_count + inspected['client']
        for link in inspected['links']:
            sinr, rssi, ap = link['sinr_db'], link['rssi_dbm'], link['ap']
            if sinr is None or not math.isfinite(sinr) or not math.isfinite(rssi):
                continue
            capacity = calculate_link_capacity(sinr, mac_efficiency,
                bandwidth_mhz=cfg.bandwidth_mhz, spatial_streams=cfg.spatial_streams,
                guard_interval_us=cfg.guard_interval_us)['link_capacity_mbps']
            row = [1., float(normalizer.rssi(rssi)), float(normalizer.sinr(sinr)),
                   float(np.clip((sinr-cfg.client_sinr_threshold_db)/access_gap_scale, -2., 2.)),
                   float(link['in_mesh']), float(link['link_valid']),
                   float(allocation['ap'] == ap), float(normalizer.throughput(capacity))]
            pairs[client_node, ap] = row
            pairs[ap, client_node] = row
