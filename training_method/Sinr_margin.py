"""Demand-aware SINR headroom: reuse the allocator's exact RU/MCS rate function."""
import math
import numpy as np
import config_radio as radio
from training_method.Client_gap_features import required_sinr


def margin_parameters(settings=None):
    settings = {} if settings is None else settings
    values = [settings.get('SINR_MARGIN_TARGET_DB', 3.0),
              settings.get('SINR_MARGIN_DEFICIT_SCALE_DB', 40.0),
              settings.get('SINR_MARGIN_AT_TARGET_SCORE', .8)]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in values) or values[0] <= 0 or values[1] <= 0 or not 0 < values[2] < 1:
        raise ValueError('SINR margin requires positive finite B/G and 0 < at-target score < 1')
    return values


def margin_rows(allocations, cfg=None, mac_efficiency=None, settings=None):
    """No hypothetical association/RU, no changes to physical allocations.

    Empty/zero-demand clients have no score and are excluded from Q. Unserved
    positive-demand clients count as zero. Unknown/infeasible margins are null,
    never an invented SINR requirement. Positive headroom is NOT display-clipped.
    """
    cfg = radio.channel_config() if cfg is None else cfg
    target, deficit, at_target = margin_parameters(settings)
    rows = []
    for allocation in allocations:
        demand = float(allocation['demand_mbps'])
        if not math.isfinite(demand) or demand < 0:
            raise ValueError('Demand must be finite and nonnegative')
        result = dict(required_sinr_db=None, sinr_margin_db=None,
                      margin_known=False, resource_feasible=False, sinr_margin_score=None)
        if demand > 0:
            result['sinr_margin_score'] = 0.0
            if allocation['ap'] >= 0 and allocation['ru_tones'] > 0 and allocation['time_fraction'] > 0:
                needed = required_sinr(demand, allocation['ru_tones'], allocation['time_fraction'],
                                       cfg, mac_efficiency)
                result['resource_feasible'] = needed is not None
                if needed is not None:
                    actual = allocation['sinr_db']
                    if actual is None or not math.isfinite(actual):
                        raise ValueError('Associated client must have a finite SINR')
                    margin = float(actual - needed)
                    score = (at_target * max(0., 1. + margin / deficit) if margin < 0 else
                             at_target + (1. - at_target) * min(margin / target, 1.))
                    result.update(required_sinr_db=float(needed), sinr_margin_db=margin,
                                  margin_known=True, sinr_margin_score=float(score))
        rows.append(result)
    return rows


def sinr_margin_score(allocations, cfg=None, mac_efficiency=None, settings=None):
    scores = [row['sinr_margin_score'] for row in margin_rows(allocations, cfg, mac_efficiency, settings)
              if row['sinr_margin_score'] is not None]
    return float(np.mean(scores)) if scores else 0.0
