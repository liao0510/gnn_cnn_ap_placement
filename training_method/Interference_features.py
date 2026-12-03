"""Observed AP->client interference pairs, without trial actions or RF changes."""
import math
import numpy as np
from method.Cal_SNR import calculate_noise_dbm

INTERFERENCE_STATE_VERSION = 'interference_pairs_v6'
# Keep v4's first 35 fields intact. The extra scalar preserves reference SINR
# without display clipping. An even packed width also distinguishes v6 from
# every historic v3/v5 (odd-width) checkpoint without guessing its slot count.
INTERFERENCE_CORE_FEATURES = 36
CLIENT_REFERENCE_SINR = 35
INTERFERENCE_PAIR_FIELDS = (
    'known', 'rssi', 'candidate_sinr', 'in_mesh', 'eligible', 'serving',
    'reference', 'reference_known', 'interference_share', 'sinr_loss',
)
INTERFERENCE_PAIR_FEATURES = len(INTERFERENCE_PAIR_FIELDS)


def interference_slots(width):
    """Return saved slots for v6/v7, distinguished from historic odd widths."""
    extra = int(width) - interference_core(width)
    return extra // INTERFERENCE_PAIR_FEATURES if extra > 0 and extra % INTERFERENCE_PAIR_FEATURES == 0 else 0


def interference_core(width):
    # v7 widths end in 8; v6 end in 6. Historic v3/v5 widths are odd.
    return 58 if int(width) > 58 and (int(width)-58) % 10 == 0 else 36


def pack_interference_pairs(nodes, network, ap_count, slots, normalizer, cfg, loss_scale, core_width=INTERFERENCE_CORE_FEATURES):
    """Keep every observed pair, including failed links and idle/non-Mesh APs.

    Reference = actual serving AP, else best finite already-placed Mesh AP.
    Reference is NOT an invented association/RU. Non-serving AP i's share and
    loss use P_i/(N+I) and 10log10((N+I)/(N+I_without_i)), respectively.
    The reference AP has zero interference share/loss. No power subtraction,
    re-association, scheduling, environment mutation, or future AP evaluation.
    Both directions store the SAME downlink measurement, never uplink SINR.
    """
    if not math.isfinite(loss_scale) or loss_scale <= 0:
        raise ValueError('Interference loss scale must be positive and finite')
    expected = core_width + slots * INTERFERENCE_PAIR_FEATURES
    if len(nodes) > slots or nodes.shape[1] != expected:
        raise ValueError('State node shape does not fit saved interference slots')
    allocations, inspected_rows = network['allocation_results'], network['client_links']
    if len(allocations) != len(inspected_rows):
        raise ValueError('Provide observed links for every client allocation')
    pairs = nodes[:, core_width:].reshape(len(nodes), slots, INTERFERENCE_PAIR_FEATURES)
    noise = 10. ** (calculate_noise_dbm(cfg) / 10.)
    indices = np.arange(ap_count)
    for client, (allocation, inspected) in enumerate(zip(allocations, inspected_rows)):
        client_node = ap_count + client
        if inspected['client'] != client or client_node >= len(nodes):
            raise ValueError('Client link order must match state client order')
        observed = {}
        powers = np.zeros(ap_count, dtype=np.float64)
        for link in inspected['links']:
            ap, rssi, sinr = link['ap'], link['rssi_dbm'], link['sinr_db']
            if not 0 <= ap < ap_count or ap in observed:
                raise ValueError('Observed AP indices must be unique and in range')
            observed[ap] = link
            if rssi is not None and math.isfinite(rssi):
                powers[ap] = 10. ** (rssi / 10.)
        if not np.all(np.isfinite(powers)):
            raise ValueError('Received interference powers must be finite')
        finite = {ap: link for ap, link in observed.items()
                  if link['rssi_dbm'] is not None and math.isfinite(link['rssi_dbm'])
                  and link['sinr_db'] is not None and math.isfinite(link['sinr_db'])}
        serving = allocation['ap']
        if serving >= 0:
            if serving not in finite:
                raise ValueError('Serving AP must have a finite observed link')
            reference = serving
        else:
            candidates = [ap for ap in finite if finite[ap]['in_mesh']]
            reference = max(candidates, key=lambda ap: (finite[ap]['sinr_db'], -ap)) if candidates else -1
        known = reference >= 0
        other = indices != reference
        powers *= cfg.access_interference_weight
        total = noise + powers[other].sum() if known else noise
        if known:
            nodes[client_node, CLIENT_REFERENCE_SINR] = (finite[reference]['sinr_db'] - normalizer.SINR_MIN) / (normalizer.SINR_MAX - normalizer.SINR_MIN)
        for ap, link in finite.items():
            share = loss = 0.
            if known and ap != reference:
                without = noise + powers[other & (indices != ap)].sum()
                share = float(powers[ap] / total)
                loss = max(0., float(10. * np.log10(total / without)))
            # New pair RF fields deliberately do not use display clipping:
            # very weak powers and high SINR remain distinguishable.
            row = [1., (link['rssi_dbm'] - normalizer.RSSI_MIN) / (normalizer.RSSI_MAX - normalizer.RSSI_MIN),
                   (link['sinr_db'] - normalizer.SINR_MIN) / (normalizer.SINR_MAX - normalizer.SINR_MIN),
                   float(link['in_mesh']), float(link['link_valid']), float(ap == serving),
                   float(known and ap == reference), float(known), share, loss / loss_scale]
            pairs[ap, client_node] = pairs[client_node, ap] = row
