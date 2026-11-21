"""Capped client association metric; does not change associations or OFDMA."""
from collections import Counter
import math
import numbers


def validate_client_cap(client_cap):
    if isinstance(client_cap, bool) or not isinstance(client_cap, numbers.Integral) or client_cap < 1:
        raise ValueError('LOAD_BALANCE_CLIENT_CAP must be a positive integer')
    return int(client_cap)


def load_balance_score(allocation_results, client_cap=2):
    """sum(min(n_i, cap)) / ALL positive-demand clients, unassociated included.

    No positive-demand clients -> 0 for reward; reports may represent it as None.
    With 5 APs/10 clients/cap=2, perfect association with two per AP scores one.
    For other budgets the attainable maximum can be below one.
    """
    cap = validate_client_cap(client_cap)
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
    return sum(min(count, cap) for count in loads.values()) / clients if clients else 0.0
