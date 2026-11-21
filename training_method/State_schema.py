"""Versioned shapes; defaults describe v4, state_spec resolves each snapshot."""
import math
from training_method.Link_relation_features import (RELATION_STATE_VERSION,
                                                    CORE_NODE_FEATURES, RELATION_FEATURES)
from training_method.AP_context_features import (MARGIN_STATE_VERSION, MARGIN_RELATION_STATE_VERSION,
                                                MARGIN_NODE_FEATURES, FEATURE_SCALES)
LEGACY_STATE_VERSION = 'residual_demand_v1'
GAP_STATE_VERSION = 'sinr_gap_v2'
CNN_CHANNELS = 9
LEGACY_NODE_FEATURES = 15
NODE_FEATURES = MARGIN_NODE_FEATURES
VERSIONS = {LEGACY_STATE_VERSION: LEGACY_NODE_FEATURES, GAP_STATE_VERSION: 21,
            MARGIN_STATE_VERSION: MARGIN_NODE_FEATURES, MARGIN_RELATION_STATE_VERSION: MARGIN_NODE_FEATURES}
VERSIONS[RELATION_STATE_VERSION] = CORE_NODE_FEATURES


def state_spec(settings=None, *, snapshot=None):
    if snapshot is not None:
        settings = snapshot.get('training', {})
        saved = snapshot.get('state_features')
        version = settings.get('STATE_FEATURE_VERSION', LEGACY_STATE_VERSION)
        if saved is not None and saved.get('version') != version:
            raise ValueError('Checkpoint state feature versions disagree')
    else:
        saved = None
        if settings is None:
            import config
            settings = config.snapshot()
        version = settings.get('STATE_FEATURE_VERSION', LEGACY_STATE_VERSION)
    if version not in VERSIONS:
        raise ValueError('Unknown STATE_FEATURE_VERSION {!r}'.format(version))
    if version != LEGACY_STATE_VERSION:
        for key in ('ACCESS_SINR_GAP_SCALE_DB', 'DEMAND_SINR_GAP_SCALE_DB'):
            value = settings.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('{} must be positive and finite for sinr_gap_v2'.format(key))
    if version in (MARGIN_STATE_VERSION, MARGIN_RELATION_STATE_VERSION):
        for key in FEATURE_SCALES:
            value = settings.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError('{} must be positive and finite for margin states'.format(key))
    result = {'version': version, 'cnn_channels': CNN_CHANNELS, 'node_features': VERSIONS[version]}
    if version in (RELATION_STATE_VERSION, MARGIN_RELATION_STATE_VERSION):
        slots = settings.get('MAX_NODES')
        if type(slots) is not int or slots < 1:
            raise ValueError('Link-relation state requires a positive integer MAX_NODES')
        core = VERSIONS[version]
        result.update(core_node_features=core, relation_features=RELATION_FEATURES,
                      relation_slots=slots, node_features=core+slots*RELATION_FEATURES)
    if saved is not None and any(saved.get(key) != value for key, value in result.items()):
        raise ValueError('Checkpoint state feature dimensions disagree')
    return result
