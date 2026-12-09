"""AP/client placement settings. Physical and OFDMA settings: config_radio.py."""
ENVIRONMENT_VERSION = 'ap_mesh_access_weighted_sinr_ofdma_v3'
# 干擾係數統一設定於 config_radio.py：ACCESS_INTERFERENCE_WEIGHT / MESH_INTERFERENCE_WEIGHT。
# 訓練使用的模型入口：只需修改 MODEL_MODULE，架構版本由 catalog 自動取得。
# 'networks.cnn_network.network'          : CNN；v7 把完整節點/鄰接資料逐點投影到精確格點，無 GNN。
# 'networks.gnn_network.network'          : GNN；v7 使用 AP/client + 地圖 patch 圖，無卷積。
# 'networks.gnn_cnn_attention.network'    : 原有完整 CNN+GNN+AP/client attention
# 'networks.gnn_cnn_network.network'      : 輕量 CNN+GNN，無 attention
# 'networks.gnn_cnn_multiscale.network'   : GNN 特徵提早融合到多尺度 CNN（預設）
# 'networks.gnn_cnn_bidirectional.network': CNN→GNN→CNN 雙向融合＋逐對 AP/client 鏈路特徵（新增）
# 'networks.gnn_cnn_relation_aggregation.network': 分關係聚合 CNN+GNN；服務／干擾／未滿足需求分開，保留 count／sum／max（v6/v7）。
# 'networks.transformer_network.network' : patch/node Transformer 比較模型
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'  # GNN 格點特徵提早進入多尺度 CNN。
TRAIN_MODEL_MODULES = ['networks.cnn_network.network',
                       'networks.gnn_network.network',
                       'networks.gnn_cnn_multiscale.network',
                       'networks.gnn_cnn_bidirectional.network',
                       'networks.gnn_cnn_relation_aggregation.network',
                       'networks.transformer_network.network']
# TRAIN_MODEL_MODULES = ['networks.cnn_network.network',
#                        'networks.gnn_network.network',
#                        'networks.gnn_cnn_multiscale.network',
#                        'networks.gnn_cnn_bidirectional.network',
#                        'networks.transformer_network.network']  # None：直接執行 train 只跑 MODEL_MODULE；批次比較可填模型入口 list。
# 例如 ['networks.gnn_cnn_multiscale.network', 'networks.gnn_cnn_bidirectional.network']
# 新模型單獨訓練：MODEL_MODULE = 'networks.gnn_cnn_relation_aggregation.network'，並設 TRAIN_MODEL_MODULES = None。
# 新模型加入批次比較：手動將上述新模型路徑加到 TRAIN_MODEL_MODULES。

# 隱藏特徵通道設定：預設完全沿用原模型寬度，只改寬度、不改層數。
# 這些不是 state 輸入欄位數；raster 語意通道及 GNN 特徵欄位由 State_schema 決定（v7 為25通道）。
# 輕量 CNN+GNN / multiscale / bidirectional 共用：
CNN_LITE_CHANNELS = (12, 24, 32, 8, 12, 16)  # local、coarse、dilated context、global、restore、output。
GNN_LITE_CHANNELS = (32, 32, 32)  # node embedding、message 1、message 2；雙向模型三值須相同。
GNN_PAIR_CHANNELS = 8            # AP 幾何／逐對干擾 MLP 寬度；雙向模型由 link GNN 處理，不使用此項。
GNN_SPATIAL_CHANNELS = 8         # 每個節點投影到格點的維度；AP/client 分開，故實際 raster 為此值×2。
GNN_GLOBAL_CHANNELS = 16         # 全域圖摘要投影；僅 lite / multiscale 使用。
FUSION_CHANNELS = 16             # 輕量系列融合後的 CNN 通道。
CRITIC_HIDDEN_UNITS = (64, 32)    # 輕量系列及 Transformer 的 value head。
BIDIRECTIONAL_CONTEXT_CHANNELS = (16, 24, 12, 8)  # relation local、coarse、restore、global。
# 單分支比較模型：
CNN_ONLY_CHANNELS = (64, 128, 128, 128)  # 四層 CNN filters。
CNN_NODE_CHANNELS = 16                  # v7: 每個節點逐點投影後散佈至 AP/client 格點；無圖聚合。
GNN_GRID_PATCH_SIZE = 16                # v7 純 GNN: 地圖平均池化為 patch 節點，再與 AP/client 圖融合。
GNN_ONLY_CHANNELS = (64, 64, 128)        # 三層 node Dense units。
GNN_ONLY_GLOBAL_UNITS = 128             # 全域圖摘要。
GNN_ONLY_SPATIAL_UNITS = 128            # 每個候選格點的特徵。
BASELINE_CRITIC_UNITS = (128, 64)       # CNN-only / GNN-only / 完整 attention 的 value head。
# 原完整 CNN+GNN+attention 模型（不套用 CNN_LITE / GNN_LITE）：
ATTENTION_CNN_CHANNELS = (16, 24, 40, 64)  # 四個 encoder / decoder 尺度。
ATTENTION_CONTEXT_CHANNELS = 96           # 低解析度 dilated context。
ATTENTION_POOL_CHANNELS = 16              # 三個 regional/global pooling 投影。
ATTENTION_GNN_CHANNELS = (64, 64, 128)     # 三層 GNN Dense。
ATTENTION_GRAPH_UNITS = 128               # 圖摘要。
ATTENTION_GLOBAL_CHANNELS = 16            # 圖摘要投影到 raster。
ATTENTION_UNITS = 16                      # AP/client attention 的隱藏維度。
ATTENTION_FUSION_CHANNELS = 32            # attention 融合後 CNN。
# Transformer 比較模型：
TRANSFORMER_WIDTH = 64                    # patch/node token 共用維度。
TRANSFORMER_HEADS = 4                     # WIDTH 必須可被 HEADS 整除。
TRANSFORMER_CNN_CHANNELS = (16, 12, 16)    # patch decoder、local detail、fusion。

NETWORK_VARIANT = 'default'               # 單次訓練標籤；批次時自動換成各組 name。
TRAIN_NETWORK_VARIANTS = None             # None：用上述設定；list：與 TRAIN_MODEL_MODULES 交叉訓練。
# 建議先固定 MODEL_MODULE，將 TRAIN_MODEL_MODULES 設成 None，只比較一個維度：
# TRAIN_NETWORK_VARIANTS = [
#     {'name': 'spatial8',  'GNN_SPATIAL_CHANNELS': 8},
#     {'name': 'spatial16', 'GNN_SPATIAL_CHANNELS': 16},
#     {'name': 'spatial32', 'GNN_SPATIAL_CHANNELS': 32},
# ]
# 同一組可同時覆寫多項，例如 {'name':'wide', 'GNN_LITE_CHANNELS':(64,64,64),
# 'GNN_SPATIAL_CHANNELS':16, 'CNN_LITE_CHANNELS':(16,32,48,8,16,24), 'FUSION_CHANNELS':24}。
# 改寬度需重新訓練；predict 依模型 config.json 保存的維度重建，不使用目前的寬度。
# residual_demand_v1：原有 15 維；sinr_gap_v2：新增 6 個 client 欄位，共 21 維。
# sinr_margin_v4：35 維，新增負載、干擾損失、AP 距離、需求 SINR 與正負餘裕。
# interference_pairs_v6：保留 v4 前35欄，增加參考SINR與逐對AP→client干擾。
# 36+10×MAX_NODES 維；已放置AP的觀測，不試放、不新增objective。
# resource_pressure_v7：58+10×MAX_NODES 維；增加多服務1人的RU、所需SINR、餘裕/缺口、不可達旗標。
# raster增加16通道：精確client缺口/餘裕、AP負載與多尺度壓力圖。完整欄位見 NETWORK_MODELS.md。
# 回到 sinr_margin_v4 可做新增特徵前後比較，五項reward權重保持相同。
# 舊實驗仍可選 residual_demand_v1 / sinr_gap_v2，依快照重建，不改寫舊權重。
# 雙向模型開啟逐對鏈路時，v2→link_relation_v3，v4→link_margin_v5。
STATE_FEATURE_VERSION = 'interference_pairs_v6'  # 11/22 特徵：9 個 raster 通道、36 個核心欄位＋逐對10欄；所有消融模型共用。
BIDIRECTIONAL_LINK_FEATURES = True
ACCESS_SINR_GAP_SCALE_DB = 40.0  # 接入缺口 / 此固定尺度，clip 至 [0, 1]。
DEMAND_SINR_GAP_SCALE_DB = 40.0  # Demand 缺口 / 此固定尺度，clip 至 [0, 1]。
AP_CLIENT_COUNT_SCALE = 10.0    # AP 服務人數 / 此固定值；不截斷，保留超過 10 人的差別。
AP_DISTANCE_SCALE_METERS = 20.0 # 公尺座標、最近 AP 距離及逐對距離的固定尺度；不依情境縮放。
INTERFERENCE_LOSS_SCALE_DB = 40.0 # 移除單一干擾 AP 後的 SINR 改善 / 此值；不截斷。
SINR_MARGIN_FEATURE_SCALE_DB = 40.0 # 所需 SINR 與帶正負號餘裕的固定尺度；不截斷。
MAP_DIR = 'maps_200_200'
EPISODES = 2000
LR = 0.0003                     # PPO 的 Adam learning rate。
GAMMA = 0.99                    # 折扣率：越接近 1，越重視後續 AP 的 reward。
N_CLIENT = 10
AP_AMOUNT = 5                    # Total APs, all placed by the policy.
CLIENT_DEMAND = 100.0
MAX_NODES = 64
RANDOM_SEED = None
# PPO-Clip 訓練參數（不影響 reward、channel model、Mesh 或 OFDMA 定義）。
TRAINING_ALGORITHM = 'ppo_clip_v1'  # 記錄到實驗快照；本訓練程式使用 PPO-Clip。
ROLLOUT_EPISODES = 32           # 每批收集的完整 episodes；5 AP 時為 160 transitions。
PPO_MINIBATCH_SIZE = 40         # 每次 optimizer 更新的 transitions 數；最後不足一批仍更新。
PPO_EPOCHS = 5                  # 同一 rollout 重複訓練幾輪；每輪重新打亂 mini-batches。
PPO_CLIP_EPSILON = 0.2          # PPO 機率比 clipping 範圍 [1-epsilon, 1+epsilon]。
GAE_LAMBDA = 0.95               # GAE 優勢估計的 lambda；1 為完整 episode 的 MC return 減 value。
PPO_ENTROPY_COEF = 0.01         # Loss 減去此係數乘 entropy，鼓勵探索；0 關閉此項。
PPO_VALUE_CLIP_EPSILON = None   # None: 一般 value MSE；正數: 相對舊 value 的絕對 clipping 幅度。
PPO_TARGET_KL = 0.02            # None: 跑滿 epochs；正數: mini-batch approximate KL > 1.5 倍時提早停止。
PPO_SHUFFLE_MINIBATCHES = True  # 每個 PPO epoch 重新打亂 rollout，False 可用於重現/除錯。
PPO_ADAM_EPSILON = 1e-5         # Adam 分母的數值穩定常數，與 PPO clipping epsilon 不同。
CRITIC_LOSS_WEIGHT = 0.5        # 總 loss = actor + 此係數 * value MSE - entropy 項。
GRADIENT_CLIP_NORM = 1.0        # 每個 mini-batch 累積完成後才限制梯度 global norm。
TRAIN_MICROBATCH_SIZE = 2       # 一次前後向計算的 transitions 數；滿一個 PPO mini-batch 才更新。
NORMALIZE_ADVANTAGES = True     # 整批 rollout 的 actor advantage 正規化一次，所有 epochs 共用。
VALIDATION_INTERVAL = 100       # 到達此間隔後，在下一次更新完成時驗證；最後一定驗證。
VALIDATION_EPISODES = 20        # 固定的地圖/client 情境數。
VALIDATION_RANDOM_SEED = 20261030
VALIDATION_MAP_DIR = None       # None: 自動保留部分地圖；也可指定獨立驗證地圖資料夾。
VALIDATION_MAP_FRACTION = 0.2    # 自動保留地圖比例；只有一張圖時使用不同的固定 clients。
BEST_MODEL_FILENAME = 'best_model.keras'
#objective 權重設定
COVERAGE_REWARD_WEIGHT = 0.2
THROUGHPUT_REWARD_WEIGHT = 0.5
REQUIRE_MESH_CONNECTIVITY = False  # 暫停硬性部署連通限制；允許孤立AP，Mesh edge仍須通過原雙向門檻。
CONNECTIVITY_REWARD_WEIGHT = 0.1  # 最大連通群AP數 / 已部署AP數；單步reward使用比例增量，零AP為0。
LOAD_BALANCE_REWARD_WEIGHT = 0.2  # 第四個正式 objective。
LOAD_BALANCE_MODE = 'resource_load' # L=A*max(0,1-kappa*E)，A為正需求client連線比例。
LOAD_BALANCE_RESOURCE_THRESHOLD = 1.0 # rho_i=sum(D_u/C_full_ui)；E=sum(max(rho_i-此值,0))。
LOAD_BALANCE_RESOURCE_KAPPA = 0.4 # 直接乘E；吸收舊0.2*2.0係數，並非新舊分數等價。
LOAD_BALANCE_CLIENT_CAP = 2       # 僅舊client_count模式使用；保留歷史模型重播。
LOAD_BALANCE_OVERLOAD_STRENGTH = 2.0 # 僅舊client_count模式使用；新模式不讀此懲罰值。
                                   # L=正需求client連線率 × max(0,1-0.2×此值×所有AP超額人數總和)。
                                   # 全員連線且只有一AP超額1人：1→0.8、2→0.6；0只看連線率。
                                   # None：重跑舊 sum(min(n_i,CAP))/全部正需求client數 算法。
REWARD_OBJECTIVE_VERSION = 'soft_mesh_ratio_resource_load_v5'
SINR_LOSS_REWARD_WEIGHT = 0.00 # 新第五項：直接扣除每次放置的 H_t，不是 H_t 的增量。0 可消融。
SINR_LOSS_SCALE_DB = 10.0      # B：既有正需求連線的 SINR 下降 / B，截斷至 [0,1]；斷線為1。
                             # H_t 以全部正需求client數為分母；重新關聯後比較實際服務SINR。
                             # 驗證分數扣 weight * sum(H_t)，不再平均除以AP數。
SINR_MARGIN_REWARD_WEIGHT = 0.0 # 舊快照相容用；新訓練不把SINR餘裕列為objective。
# 以下餘裕參數仍供既有特徵、診斷與舊模型使用，不更動特徵設計。
SINR_MARGIN_TARGET_DB = 3.0     # B：滿足目前 RU/demand 的 SINR 後，再多 3 dB 才得 1。
SINR_MARGIN_DEFICIT_SCALE_DB = 40.0 # G：負餘裕扣分尺度，缺 G dB 時為 0；先沿用 40 dB。
SINR_MARGIN_AT_TARGET_SCORE = 0.8 # 剛好達標得 0.8；未連線/資源不可能達標得 0。
COVERAGE_GAIN_SCALE = 1.0        # 直接使用 coverage 比例增量；不再於 +25% 時飽和。
THROUGHPUT_GAIN_SCALE = 1.0      # 直接使用達成率增量；仍保留正負號與原本 conn/gamma。
# 需求熱圖是輸入特徵，不改變原始 demand、AP-client SINR 或 RU 分配。
CLIENT_DENSITY_SIGMAS_METERS = (1.0, 3.0)  # 局部／較大範圍的 Gaussian 需求密度。
CLIENT_DENSITY_REFERENCE_MBPS = 100.0      # 熱圖用 density/(density+reference) 壓至 [0,1)。
MODEL_DIR = 'model'
RUN_PREFIX = 'AP_MESH_OFDMA'
MODEL_FILENAME = 'model.keras'
CHECKPOINT_INTERVAL = 100
SHOW_TRAINING_PLOTS = False
PRINT_MODEL_SUMMARY = True
RSSI_RAY_STEPS = 128
RSSI_ROW_CHUNK = 16
PREDICT_MODEL_PATH = None        # 最新完成且環境/架構相容的 best model；SINR 新環境需重新訓練。
PREDICT_MAP_PATH = 'maps_200_200/map_0000.json'
PREDICT_AP_COUNT = 5
PREDICT_CLIENT_COUNT = 10
PREDICT_CLIENT_DEMAND_MBPS = 100.0
PREDICT_CLIENT_POSITIONS = None
PREDICT_CLIENT_DEMANDS = None
PREDICT_RANDOM_SEED = 42
PREDICT_OUTPUT_DIR = 'prediction_results'
SHOW_PREDICTION_PLOTS = True
PRINT_PREDICTION_MODEL_SUMMARY = False


def snapshot():
    from copy import deepcopy
    from networks.catalog import model_spec
    from networks.settings import resolve_network_settings, validate_model_widths
    result = deepcopy({key: value for key, value in globals().items() if key.isupper()})
    result.update(resolve_network_settings())
    validate_model_widths(MODEL_MODULE, result)
    result['MODEL_ARCHITECTURE'] = model_spec(MODEL_MODULE)['architecture']
    if MODEL_MODULE == 'networks.gnn_cnn_bidirectional.network' and BIDIRECTIONAL_LINK_FEATURES:
        if STATE_FEATURE_VERSION == 'sinr_margin_v4':
            result['STATE_FEATURE_VERSION'] = 'link_margin_v5'
        elif STATE_FEATURE_VERSION == 'sinr_gap_v2':
            result['STATE_FEATURE_VERSION'] = 'link_relation_v3'
    return result


def __getattr__(name):
    # 舊程式仍可讀取 config.MODEL_ARCHITECTURE；避免另外手動維護第二個選項。
    if name == 'MODEL_ARCHITECTURE':
        from networks.catalog import model_spec
        return model_spec(MODEL_MODULE)['architecture']
    raise AttributeError(name)


def reward_settings(settings=None):
    """Absent new weights in old snapshots remain zero (never adopt new objectives)."""
    settings = snapshot() if settings is None else settings
    result = {key: value for key, value in settings.items()
              if key.endswith('_REWARD_WEIGHT') or key.endswith('_GAIN_SCALE')}
    result['LOAD_BALANCE_REWARD_WEIGHT'] = settings.get('LOAD_BALANCE_REWARD_WEIGHT', 0.0)
    result['REQUIRE_MESH_CONNECTIVITY'] = settings.get('REQUIRE_MESH_CONNECTIVITY', False)
    result['LOAD_BALANCE_CLIENT_CAP'] = settings.get('LOAD_BALANCE_CLIENT_CAP', 2)
    result['LOAD_BALANCE_OVERLOAD_STRENGTH'] = settings.get('LOAD_BALANCE_OVERLOAD_STRENGTH')
    result['LOAD_BALANCE_MODE'] = settings.get('LOAD_BALANCE_MODE', 'client_count')
    result['LOAD_BALANCE_RESOURCE_KAPPA'] = settings.get('LOAD_BALANCE_RESOURCE_KAPPA', .4)
    result['LOAD_BALANCE_RESOURCE_THRESHOLD'] = settings.get('LOAD_BALANCE_RESOURCE_THRESHOLD', 1.)
    result['SINR_MARGIN_REWARD_WEIGHT'] = settings.get('SINR_MARGIN_REWARD_WEIGHT', 0.0)
    result['SINR_LOSS_REWARD_WEIGHT'] = settings.get('SINR_LOSS_REWARD_WEIGHT', 0.0)
    result['SINR_LOSS_SCALE_DB'] = settings.get('SINR_LOSS_SCALE_DB', 10.0)
    result['REWARD_OBJECTIVE_VERSION'] = settings.get('REWARD_OBJECTIVE_VERSION', 'legacy_final_objective')
    for key, default in (('SINR_MARGIN_TARGET_DB', 3.0),
                         ('SINR_MARGIN_DEFICIT_SCALE_DB', 40.0),
                         ('SINR_MARGIN_AT_TARGET_SCORE', 0.8)):
        result[key] = settings.get(key, default)
    return result
