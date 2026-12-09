"""Observed placement damage to previously associated positive-demand clients.

Compare actual serving SINR after re-association, not a frozen old AP link.
No placement trials, RF calculations, state features, or scheduler mutations.
"""
import math
from training_method.Mesh_constraint import connectivity_reward_weight


def loss_parameters(settings):
    scale = float(settings.get('SINR_LOSS_SCALE_DB', 10.0))
    weight = float(settings.get('SINR_LOSS_REWARD_WEIGHT', 0.0))
    margin_weight = float(settings.get('SINR_MARGIN_REWARD_WEIGHT', 0.0))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('SINR_LOSS_SCALE_DB must be finite and positive')
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('SINR_LOSS_REWARD_WEIGHT must be finite and nonnegative')
    if not math.isfinite(margin_weight) or margin_weight < 0:
        raise ValueError('SINR_MARGIN_REWARD_WEIGHT must be finite and nonnegative')
    if weight > 0 and margin_weight > 0:
        raise ValueError('Choose SINR loss OR legacy SINR margin objective, not both')
    return scale, weight


def placement_sinr_loss(previous, current, settings):
    """H=sum(clipped serving-SINR declines)/all positive-demand clients.

    A previously unassociated client contributes zero. A protected client that
    disconnects contributes one. Zero-demand clients are excluded. SINR gains
    never offset another client's loss; improved re-associations cost zero.
    """
    scale, _ = loss_parameters(settings)
    old = {row.get('client', i): row for i, row in enumerate(previous)}
    new = {row.get('client', i): row for i, row in enumerate(current)}
    if len(old) != len(previous) or len(new) != len(current):
        raise ValueError('Client IDs must be unique')
    if previous and old.keys() != new.keys():
        raise ValueError('SINR loss requires the same clients before and after placement')
    details, denominator = [], 0
    for client, row in new.items():
        demand = float(row['demand_mbps'])
        if not math.isfinite(demand) or demand < 0:
            raise ValueError('Client demand must be finite and nonnegative')
        before = old.get(client)
        if before is not None and float(before['demand_mbps']) != demand:
            raise ValueError('Client demand must remain unchanged during a placement')
        positive = demand > 0
        denominator += int(positive)
        protected = bool(positive and before is not None and before['ap'] >= 0)
        disconnected, decline, value = False, 0.0, 0.0
        if protected:
            earlier = before.get('sinr_db')
            if earlier is None or not math.isfinite(float(earlier)):
                raise ValueError('Previously associated clients require finite serving SINR')
            disconnected = row['ap'] < 0
            if disconnected:
                decline, value = None, 1.0  # dB loss is undefined after disconnection.
            else:
                later = row.get('sinr_db')
                if later is None or not math.isfinite(float(later)):
                    raise ValueError('Associated clients require finite serving SINR')
                decline = max(float(earlier) - float(later), 0.0)
                value = min(decline / scale, 1.0)
        details.append(dict(client=client, protected=protected, disconnected=disconnected,
            previous_ap=before['ap'] if before else -1, ap=row['ap'],
            previous_sinr_db=before.get('sinr_db') if before else None,
            sinr_db=row.get('sinr_db'), sinr_loss_db=decline, normalized_loss=value))
    return dict(sinr_loss=sum(row['normalized_loss'] for row in details) / denominator if denominator else 0.0,
        protected_clients=sum(row['protected'] for row in details),
        disconnected_clients=sum(row['disconnected'] for row in details), clients=details)


def validation_objective(metrics, settings):
    """Final weighted metrics minus trajectory damage; includes soft Mesh ratio."""
    _, weight = loss_parameters(settings)
    loss = metrics.get('sinr_loss_sum')
    if weight and (loss is None or not math.isfinite(float(loss)) or loss < 0):
        raise ValueError('SINR-loss validation requires finite nonnegative trajectory sinr_loss_sum')
    return (settings['COVERAGE_REWARD_WEIGHT'] * metrics['coverage']
        + settings['THROUGHPUT_REWARD_WEIGHT'] * (metrics['mean_satisfaction'] or 0.0)
        + connectivity_reward_weight(settings) * metrics.get('mesh_connectivity', 0.0)
        + settings.get('LOAD_BALANCE_REWARD_WEIGHT', 0.0) * (metrics['load_balance'] or 0.0)
        + settings.get('SINR_MARGIN_REWARD_WEIGHT', 0.0) * (metrics.get('sinr_margin') or 0.0)
        - weight * (loss or 0.0))
