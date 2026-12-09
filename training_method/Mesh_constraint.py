"""Optional hard Mesh placement constraint and saved connectivity objective modes.

No state features, access SINR, RU scheduling, or PPO math are changed here.
Snapshots without REQUIRE_MESH_CONNECTIVITY retain their historical behavior.
"""
import numpy as np
from method.Cal_SNR import as_numpy, calculate_noise_dbm, mesh_sinr_matrix


def requires_mesh(settings):
    enabled = (settings or {}).get('REQUIRE_MESH_CONNECTIVITY', False)
    if type(enabled) is not bool:
        raise ValueError('REQUIRE_MESH_CONNECTIVITY must be a boolean')
    return enabled


def connectivity_reward_weight(settings):
    """Connectivity is diagnostic, never an objective under the hard constraint."""
    return 0.0 if requires_mesh(settings) else settings.get('CONNECTIVITY_REWARD_WEIGHT', 0.0)


def connectivity_reward_mode(settings):
    """Keep historical checkpoint join bonuses separate from the ratio objective."""
    if requires_mesh(settings):
        return 'disabled_mesh_is_hard_constraint'
    if settings.get('REWARD_OBJECTIVE_VERSION') in ('soft_mesh_ratio_coverage_throughput_load_v4',
                                                 'soft_mesh_ratio_resource_load_v5'):
        return 'largest_component_ratio_gain'
    return 'first_ap_is_mesh_seed_else_join_previous_serving_mesh'


def validate_mesh_settings(settings, cfg):
    if (requires_mesh(settings) and settings.get('AP_AMOUNT', 2) >= 3
            and cfg.mesh_interference_weight * 10. ** (cfg.mesh_snr_threshold_db / 10.) >= 1.):
        raise ValueError('Mesh SINR threshold/weight cannot support a connected graph of >=3 APs: '
                         'MESH_INTERFERENCE_WEIGHT must be < 10**(-MESH_SNR_THRESHOLD_DB/10). '
                         'Use the intended 4 dB experiment settings; the constraint is not relaxed.')


class MeshPlacementConstraint:
    def __init__(self, settings, cfg, shape):
        self.enabled = requires_mesh(settings)
        self.cfg = cfg
        self.shape = tuple(shape)
        self.reachable = np.zeros(self.shape, dtype=bool)
        self.ap_count = 0
        self.positions, self.forward_maps, self.reverse_maps = [], [], []
        validate_mesh_settings(settings, cfg)

    def apply(self, base_mask):
        """The first AP is unrestricted; subsequent APs need >=1 Mesh edge."""
        base_mask = np.asarray(base_mask, dtype=bool)
        if base_mask.shape != self.shape:
            raise ValueError('Mesh constraint and placement map shapes must match')
        if not self.enabled or not self.ap_count:
            return base_mask
        available = base_mask & self.reachable
        if not np.any(available):
            raise ValueError(
                f'No mesh-connected valid placement positions for AP {self.ap_count + 1}; '
                f'bidirectional AP-AP {self.cfg.mesh_link_metric} must reach {self.cfg.mesh_snr_threshold_db:g} dB '
                f'(Mesh interference weight={self.cfg.mesh_interference_weight:g}). '
                'The hard constraint is not relaxed.')
        return available

    def record_ap(self, position, forward_map, network, simulator, *, prepare_next=True):
        if not self.enabled:
            return
        x, y = position
        if self.ap_count and not self.reachable[y, x]:
            raise ValueError('Selected AP violates the Mesh placement constraint')
        # Verify actual two-way edges after placement as well as before sampling.
        if not network['mesh_connected'] or not all(network['in_mesh']):
            raise ValueError('Actual AP-AP links violate the Mesh placement constraint')
        self.ap_count += 1
        if not prepare_next:
            return
        # Same physical/reference RSSI choice as run_network_environment.
        # Compute/cache one reverse map per placed AP; do not trial-place APs or
        # alter any AP-client interference, allocation, or observation features.
        reverse_map, _ = simulator.calculate_reverse_signal_map(position)
        forward = as_numpy(forward_map)
        reverse = as_numpy(reverse_map)
        if self.cfg.mesh_interference_weight == 0 or not self.cfg.mesh_use_physical_rssi:
            forward = np.clip(forward, -100., -20.)
            reverse = np.clip(reverse, -100., -20.)
        if forward.shape != self.shape or reverse.shape != self.shape:
            raise ValueError('Mesh RSSI maps must match the placement map shape')
        if self.cfg.mesh_interference_weight > 0:
            self.positions.append(tuple(position))
            self.forward_maps.append(forward)
            self.reverse_maps.append(reverse)
            self._refresh_weighted_reachable()
            return
        noise = calculate_noise_dbm(self.cfg)
        # Float64 subtraction matches build_ap_mesh's float(rssi) - noise.
        snr = np.minimum(forward.astype(float), reverse.astype(float)) - noise
        self.reachable |= np.isfinite(snr) & (snr >= self.cfg.mesh_snr_threshold_db)

    def _refresh_weighted_reachable(self):
        """Vectorized candidate graph check, bounded memory, no per-cell RF calls.

        Cached forward/reverse rays provide old->candidate / candidate->old.
        Recompute ALL old edges under the candidate's interference, then require
        full connectivity. Old edges may disappear; new ones may restore paths.
        """
        old_count = len(self.positions)
        count = old_count + 1
        fixed = np.zeros((old_count, old_count), dtype=np.float64)
        for i, signal in enumerate(self.forward_maps):
            for j, (x, y) in enumerate(self.positions):
                if i != j and np.isfinite(signal[y, x]):
                    fixed[i, j] = 10. ** (float(signal[y, x]) / 10.)
        self.reachable.fill(False)
        flattened = self.reachable.ravel()
        for start in range(0, flattened.size, 1024):
            stop = min(start + 1024, flattened.size)
            power = np.zeros((stop-start, count, count), dtype=np.float64)
            power[:, :old_count, :old_count] = fixed
            for i in range(old_count):
                for target, source in ((power[:, i, -1], self.forward_maps[i]),
                                       (power[:, -1, i], self.reverse_maps[i])):
                    dbm = source.ravel()[start:stop].astype(np.float64)
                    target[:] = np.where(np.isfinite(dbm), np.power(10., dbm/10.), 0.)
            sinr = mesh_sinr_matrix(power, self.cfg)
            adjacent = ((sinr >= self.cfg.mesh_snr_threshold_db)
                        & (np.swapaxes(sinr, -1, -2) >= self.cfg.mesh_snr_threshold_db))
            reached = np.zeros((stop-start, count), dtype=bool)
            reached[:, 0] = True
            for _ in range(count-1):
                reached |= np.any(adjacent & reached[:, :, None], axis=1)
            flattened[start:stop] = np.all(reached, axis=1)
