"""Diagnostic state features only; do not change associations or RU allocation."""
from functools import lru_cache
import math
import config_radio as radio
from method.Cal_link_capacity import MCS_TABLE, calculate_link_capacity


@lru_cache(maxsize=256)
def _rate_profile(bandwidth, streams, gi, efficiency, tones, duty, access_threshold):
    """Reuse the environment's exact effective-rate function, not a second table."""
    return tuple((max(float(row[3]), access_threshold),
                  calculate_link_capacity(max(float(row[3]), access_threshold), efficiency,
                    ru_tones=tones, bandwidth_mhz=bandwidth, spatial_streams=streams,
                    guard_interval_us=gi)['link_capacity_mbps'] * duty)
                 for row in MCS_TABLE)


def required_sinr(demand_mbps, ru_tones, duty, cfg, mac_efficiency=None):
    """None means no supported MCS can meet demand with this RU/time share."""
    efficiency = radio.MAC_EFFICIENCY if mac_efficiency is None else mac_efficiency
    profile = _rate_profile(cfg.bandwidth_mhz, cfg.spatial_streams, cfg.guard_interval_us,
                            efficiency, ru_tones, duty, cfg.client_sinr_threshold_db)
    return next((threshold for threshold, rate in profile if rate + 1e-9 >= demand_mbps), None)


def client_gap_rows(network_data, cfg, mac_efficiency=None):
    """Best mesh candidate includes BELOW-threshold links; never infer a new RU.

    Demand status is known only with an actual RU/time allocation (or zero
    demand). A gap is meaningful only when demand_known AND resource_feasible.
    Unknown/infeasible gaps use zero plus explicit flags, never fake infinity.
    """
    if len(network_data['allocation_results']) != len(network_data['client_links']):
        raise ValueError('Provide candidate links for every client allocation')
    rows = []
    for allocation, inspected in zip(network_data['allocation_results'], network_data['client_links']):
        candidates = [link for link in inspected['links'] if link['in_mesh']
                      and link['sinr_db'] is not None and math.isfinite(link['sinr_db'])]
        best = max(candidates, key=lambda link: link['sinr_db']) if candidates else None
        result = {'best_ap': best['ap'] if best else None,
                  'candidate_valid': best is not None,
                  'best_sinr_db': best['sinr_db'] if best else None,
                  'access_gap_db': max(0., cfg.client_sinr_threshold_db - best['sinr_db']) if best else 0.,
                  'required_sinr_db': None, 'demand_gap_db': 0.,
                  'demand_known': False, 'resource_feasible': False}
        if allocation['demand_mbps'] == 0:
            result.update(demand_known=True, resource_feasible=True)
        elif (allocation['ap'] >= 0 and allocation['ru_tones'] > 0
              and allocation['time_fraction'] > 0):
            needed = required_sinr(allocation['demand_mbps'], allocation['ru_tones'],
                                   allocation['time_fraction'], cfg, mac_efficiency)
            result.update(demand_known=True, resource_feasible=needed is not None,
                          required_sinr_db=needed)
            if needed is not None:
                result['demand_gap_db'] = max(0., needed - allocation['sinr_db'])
        rows.append(result)
    return rows
