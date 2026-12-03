"""Runtime network widths and frozen defaults for pre-width checkpoints (no TF)."""
from copy import deepcopy
from numbers import Integral


# These are checkpoint compatibility defaults, NOT live experiment settings.
# Never change them when tuning config.py: old weights depend on these shapes.
LEGACY_DEFAULTS = {
    'CNN_LITE_CHANNELS': (12, 24, 32, 8, 12, 16),
    'GNN_LITE_CHANNELS': (32, 32, 32),
    'GNN_PAIR_CHANNELS': 8,
    'GNN_SPATIAL_CHANNELS': 8,
    'GNN_GLOBAL_CHANNELS': 16,
    'FUSION_CHANNELS': 16,
    'CRITIC_HIDDEN_UNITS': (64, 32),
    'BIDIRECTIONAL_CONTEXT_CHANNELS': (16, 24, 12, 8),
    'CNN_ONLY_CHANNELS': (64, 128, 128, 128),
    'CNN_NODE_CHANNELS': 16,
    'GNN_GRID_PATCH_SIZE': 16,
    'GNN_ONLY_CHANNELS': (64, 64, 128),
    'GNN_ONLY_GLOBAL_UNITS': 128,
    'GNN_ONLY_SPATIAL_UNITS': 128,
    'BASELINE_CRITIC_UNITS': (128, 64),
    'ATTENTION_CNN_CHANNELS': (16, 24, 40, 64),
    'ATTENTION_CONTEXT_CHANNELS': 96,
    'ATTENTION_POOL_CHANNELS': 16,
    'ATTENTION_GNN_CHANNELS': (64, 64, 128),
    'ATTENTION_GRAPH_UNITS': 128,
    'ATTENTION_GLOBAL_CHANNELS': 16,
    'ATTENTION_UNITS': 16,
    'ATTENTION_FUSION_CHANNELS': 32,
    'TRANSFORMER_WIDTH': 64,
    'TRANSFORMER_HEADS': 4,
    'TRANSFORMER_CNN_CHANNELS': (16, 12, 16),
}


def resolve_network_settings(settings=None):
    """None reads live config; an explicit mapping uses only frozen defaults.

    All tuple lengths are fixed: this experiment controls width, not depth.
    Unknown keys are errors (callers should pass only network settings).
    """
    if settings is None:
        import config
        settings = {key: getattr(config, key, default) for key, default in LEGACY_DEFAULTS.items()}
    if not isinstance(settings, dict):
        raise ValueError('network_settings must be a dictionary')
    unknown = set(settings) - set(LEGACY_DEFAULTS)
    if unknown:
        raise ValueError('Unknown network settings: ' + ', '.join(sorted(unknown)))
    result = deepcopy(LEGACY_DEFAULTS)
    result.update(settings)
    for key, default in LEGACY_DEFAULTS.items():
        value = result[key]
        values = value if isinstance(default, tuple) else (value,)
        if isinstance(default, tuple) and (not isinstance(value, (tuple, list)) or len(value) != len(default)):
            raise ValueError('{} must contain {} positive integers'.format(key, len(default)))
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in values):
            raise ValueError('{} must contain positive integers'.format(key))
        result[key] = tuple(int(v) for v in values) if isinstance(default, tuple) else int(value)
    if result['TRANSFORMER_WIDTH'] % result['TRANSFORMER_HEADS']:
        raise ValueError('TRANSFORMER_WIDTH must be divisible by TRANSFORMER_HEADS')
    return result


def snapshot_network_settings(snapshot):
    """Missing keys in historical snapshots never inherit edited live config."""
    training = snapshot.get('training', {})
    saved = {key: training[key] for key in LEGACY_DEFAULTS if key in training}
    top = snapshot.get('network_settings')
    if top is not None:
        resolved = resolve_network_settings(top)
        training_widths = resolve_network_settings(saved)
        if any(resolved[key] != training_widths[key] for key in saved):
            raise ValueError('network_settings and training snapshot disagree')
        return resolved
    return resolve_network_settings(saved)


def validate_model_widths(module, settings):
    if module == 'networks.gnn_cnn_bidirectional.network' and len(set(settings['GNN_LITE_CHANNELS'])) != 1:
        raise ValueError('Bidirectional residual GNN requires equal GNN_LITE_CHANNELS, e.g. (32,32,32)')


def network_variants(variants, base=None):
    """Validate an entire width sweep before any expensive training starts."""
    base = resolve_network_settings(base)
    if variants is None:
        return None
    if not isinstance(variants, (list, tuple)) or not variants:
        raise ValueError('TRAIN_NETWORK_VARIANTS must be None or a nonempty list')
    result, names = [], set()
    for item in variants:
        if not isinstance(item, dict):
            raise ValueError('Each TRAIN_NETWORK_VARIANTS entry must be a dictionary')
        overrides = dict(item)
        name = overrides.pop('name', None)
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError('Each network variant needs a unique nonempty name')
        names.add(name)
        merged = dict(base)
        merged.update(overrides)
        result.append((name, resolve_network_settings(merged)))
    return result
