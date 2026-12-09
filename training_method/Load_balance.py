"""Load objective with versioned overload penalties; no association/RU changes."""
from collections import Counter
import math
import numbers


def validate_client_cap(client_cap):
    if isinstance(client_cap, bool) or not isinstance(client_cap, numbers.Integral) or client_cap < 1:
        raise ValueError('LOAD_BALANCE_CLIENT_CAP must be a positive integer')
    return int(client_cap)


def validate_overload_strength(value):
    """None selects the historical capped-association formula."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value < 0:
        raise ValueError('LOAD_BALANCE_OVERLOAD_STRENGTH must be finite and nonnegative, or None for legacy')
    return float(value)


def load_balance_parameters(settings=None):
    """Missing mode always replays the historical count objective."""
    settings = settings or {}
    mode = settings.get('LOAD_BALANCE_MODE', 'client_count')
    if mode not in ('client_count', 'resource_load'):
        raise ValueError('LOAD_BALANCE_MODE must be client_count or resource_load')
    kappa = settings.get('LOAD_BALANCE_RESOURCE_KAPPA', .4)
    threshold = settings.get('LOAD_BALANCE_RESOURCE_THRESHOLD', 1.)
    for name, value, positive in (('KAPPA', kappa, False), ('THRESHOLD', threshold, True)):
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or value < 0 or (positive and value == 0)):
            raise ValueError('LOAD_BALANCE_RESOURCE_' + name + ' must be finite and ' +
                             ('positive' if positive else 'nonnegative'))
    return mode, float(kappa), float(threshold)


def resource_load_score(allocation_results, kappa=.4, threshold=1.):
    """A * max(0, 1-kappa*sum(max(rho_i-threshold,0))).

    rho_i=sum(original demand / current-SINR full-band effective capacity).
    Positive-demand clients only; unassociated clients remain in A's denominator.
    Zero capacity on an associated positive demand means infinite pressure,
    hence zero score for positive kappa. Never use demand-capped throughput or RU
    capacity as the denominator. A zero kappa explicitly disables the penalty.
    """
    _, kappa, threshold = load_balance_parameters(dict(LOAD_BALANCE_MODE='resource_load',
        LOAD_BALANCE_RESOURCE_KAPPA=kappa, LOAD_BALANCE_RESOURCE_THRESHOLD=threshold))
    loads = {}; clients = associated = 0
    for row in allocation_results:
        demand = float(row['demand_mbps'])
        if not math.isfinite(demand) or demand < 0:
            raise ValueError('Client demands must be finite and nonnegative')
        if demand == 0:
            continue
        clients += 1
        ap = row['ap']
        if isinstance(ap, bool) or not isinstance(ap, numbers.Integral) or ap < -1:
            raise ValueError('Client association must be an integer AP ID or -1')
        if ap < 0:
            continue
        associated += 1
        capacity = float(row['access_capacity_mbps'])
        if not math.isfinite(capacity) or capacity < 0:
            raise ValueError('Full-band access capacity must be finite and nonnegative')
        pressure = demand / capacity if capacity > 0 else math.inf
        loads[int(ap)] = loads.get(int(ap), 0.) + pressure
    if not clients:
        return 0.
    association = associated / clients
    if kappa == 0:
        return association
    excess = sum(max(load-threshold, 0.) for load in loads.values())
    return association * max(0., 1.-kappa*excess)


def load_balance_from_settings(rows, settings=None, client_cap=2):
    settings = settings or {}
    mode, kappa, threshold = load_balance_parameters(settings)
    if mode == 'resource_load':
        return resource_load_score(rows, kappa, threshold)
    return load_balance_score(rows, settings.get('LOAD_BALANCE_CLIENT_CAP', client_cap),
                              settings.get('LOAD_BALANCE_OVERLOAD_STRENGTH'))


def load_balance_score(allocation_results, client_cap=2, overload_strength=None):
    """New: associated/all * max(0, 1 - .2*strength*sum(max(n_i-cap,0))).

    Missing strength keeps historic sum(min(n_i,cap))/all for old snapshots.
    Counts/denominator include only positive demands. With everyone associated,
    cap=2 and one AP serving three clients: strength=1 -> .8, strength=2 -> .6.
    Excess clients across all APs add; no hard limit on physical associations.
    No positive-demand clients -> 0 for reward; reports may represent it as None.
    """
    cap = validate_client_cap(client_cap)
    strength = validate_overload_strength(overload_strength)
    loads, clients = Counter(), 0
    for row in allocation_results:
        demand = float(row['demand_mbps'])
        if not math.isfinite(demand) or demand < 0:
            raise ValueError('Client demands must be finite and nonnegative')
        if demand == 0:
            continue
        clients += 1
        ap = row['ap']
        if isinstance(ap, bool) or not isinstance(ap, numbers.Integral) or ap < -1:
            raise ValueError('Client association must be an integer AP ID or -1')
        if ap >= 0:
            loads[int(ap)] += 1
    if not clients:
        return 0.0
    if strength is None:
        return sum(min(count, cap) for count in loads.values()) / clients
    excess = sum(max(count-cap, 0) for count in loads.values())
    return sum(loads.values()) / clients * max(0., 1.-.2*strength*excess)
