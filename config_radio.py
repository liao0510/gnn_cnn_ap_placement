"""Independently weighted Mesh and Access SINR; no channel/packet scheduling.

All deployed APs are always-on interferers, even outside the serving mesh or
without associated clients. Flat fading / constant PSD keeps reference SINR
unchanged across RUs. No inter-AP traffic, CSMA, packet or RU-position simulation.
"""
from dataclasses import dataclass
import math

ACCESS_FREQUENCY_GHZ = 5.210
ACCESS_BANDWIDTH_MHZ = 80
TX_POWER_DBM = 20.0
NOISE_FIGURE_DB = 7.0
MESH_SNR_THRESHOLD_DB = 13.0
# 舊參數名稱保留相容；現在是雙向 Mesh SINR 門檻（Mesh weight=0 時為 SNR）。
CLIENT_SINR_THRESHOLD_DB = 13.0
ACCESS_INTERFERENCE_WEIGHT = 0.1667  # AP→Client 有效干擾係數：[0,1]；0=SNR，1=完整干擾。
MESH_INTERFERENCE_WEIGHT = 0    # AP→AP 有效干擾係數：[0,1]；0=SNR，1=完整干擾。
MESH_USE_PHYSICAL_RSSI = True  # 加權 Mesh 使用真實功率；舊快照缺此欄時重播歷史截斷規則。
ACCESS_INTERFERENCE_MODEL = 'weighted_full_band_all_aps_always_on'
COVERAGE_THRESHOLD_DBM = -60.0
GRID_SIZE_METERS = 0.1
MAC_EFFICIENCY = 0.7
SPATIAL_STREAMS = 1
GUARD_INTERVAL_US = 0.8
OFDMA_SCHEDULER = 'equal_ru_round_robin'


@dataclass(frozen=True)
class ChannelConfig:
    bandwidth_mhz: int = ACCESS_BANDWIDTH_MHZ
    noise_figure_db: float = NOISE_FIGURE_DB
    mesh_snr_threshold_db: float = MESH_SNR_THRESHOLD_DB
    client_sinr_threshold_db: float = CLIENT_SINR_THRESHOLD_DB
    access_interference_model: str = ACCESS_INTERFERENCE_MODEL
    spatial_streams: int = SPATIAL_STREAMS
    guard_interval_us: float = GUARD_INTERVAL_US
    access_interference_weight: float = ACCESS_INTERFERENCE_WEIGHT
    mesh_interference_weight: float = MESH_INTERFERENCE_WEIGHT
    mesh_use_physical_rssi: bool = MESH_USE_PHYSICAL_RSSI

    @property
    def mesh_link_metric(self):
        return 'SINR' if self.mesh_interference_weight > 0 else 'SNR'

    def __post_init__(self):
        if self.bandwidth_mhz not in (20, 40, 80, 160):
            raise ValueError('HE bandwidth must be 20, 40, 80 or 160 MHz')
        if self.guard_interval_us not in (0.8, 1.6, 3.2):
            raise ValueError('HE guard interval must be 0.8, 1.6 or 3.2 us')
        if not isinstance(self.spatial_streams, int) or not 1 <= self.spatial_streams <= 8:
            raise ValueError('spatial_streams must be an integer from 1 to 8')
        if not all(math.isfinite(v) for v in (self.noise_figure_db,
                   self.mesh_snr_threshold_db, self.client_sinr_threshold_db)):
            raise ValueError('Noise figure, mesh SNR and client SINR thresholds must be finite')
        for value in (self.access_interference_weight, self.mesh_interference_weight):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Access/Mesh interference weights must be finite numbers in [0,1]')
        if type(self.mesh_use_physical_rssi) is not bool:
            raise ValueError('Mesh physical-RSSI flag must be boolean')
        if self.access_interference_model not in ('full_band_all_aps_always_on', 'weighted_full_band_all_aps_always_on'):
            raise ValueError('Unsupported access interference model')


def snapshot():
    return {key: value for key, value in globals().items() if key.isupper()}


def channel_config(settings=None):
    values = snapshot() if settings is None else settings
    if values['OFDMA_SCHEDULER'] != 'equal_ru_round_robin':
        raise ValueError('Unsupported OFDMA scheduler')
    # Old snapshots MUST NOT inherit current weights: old Mesh=SNR, Access=full SINR.
    return ChannelConfig(bandwidth_mhz=values['ACCESS_BANDWIDTH_MHZ'],
                         noise_figure_db=values['NOISE_FIGURE_DB'],
                         mesh_snr_threshold_db=values['MESH_SNR_THRESHOLD_DB'],
                         client_sinr_threshold_db=values['CLIENT_SINR_THRESHOLD_DB'],
                         access_interference_model=values['ACCESS_INTERFERENCE_MODEL'],
                         spatial_streams=values['SPATIAL_STREAMS'],
                         guard_interval_us=values['GUARD_INTERVAL_US'],
                         access_interference_weight=values.get('ACCESS_INTERFERENCE_WEIGHT', 1.0),
                         mesh_interference_weight=values.get('MESH_INTERFERENCE_WEIGHT', 0.0),
                         mesh_use_physical_rssi=values.get('MESH_USE_PHYSICAL_RSSI', False))
