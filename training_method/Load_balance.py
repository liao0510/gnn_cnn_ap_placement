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
