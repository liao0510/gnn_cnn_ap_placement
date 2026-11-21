# 模型選擇與消融實驗

訓練模型入口在 `config.py` 的 `MODEL_MODULE` 設定。預設使用提早融合的輕量
CNN + GNN；輸入資訊由獨立的 `STATE_FEATURE_VERSION` 設定。保留原有架構入口與
舊版 15 維狀態編碼，PPO、reward、AP–AP SNR、AP–client SINR 與 OFDMA 規則不變。

## 選擇模型

```python
# config.py：選一個入口，然後重新啟動訓練程式。
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'
STATE_FEATURE_VERSION = 'sinr_margin_v4'
```

| MODEL_MODULE | 架構版本 | 設計 |
|---|---|---|
| `networks.cnn_network.network` | `cnn_only_v1` | 搬移原有 CNN-only：4 層特徵卷積、2 個 BatchNorm、Actor/Critic |
| `networks.gnn_network.network` | `gnn_only_v1` | 搬移原有 GNN-only：2 輪鄰居聚合，圖摘要與候選座標融合 |
| `networks.gnn_cnn_attention.network` | `gnn_cnn_client_ap_attention_v4` | 原有完整架構，28 層 CNN encoder/decoder、2 輪 GNN、client/AP attention |
| `networks.gnn_cnn_network.network` | `gnn_cnn_spatial_lite_v1` | 新增輕量多尺度 CNN + 2 輪 GNN；無 attention；精確節點回填與全域融合 |
| `networks.gnn_cnn_multiscale.network` | `gnn_cnn_early_multiscale_v1` | GNN 格點特徵提早進入各尺度 CNN；保留精確位置捷徑，無 attention |
| `networks.gnn_cnn_bidirectional.network` | `gnn_cnn_bidirectional_links_v1` | 新增 CNN→節點取樣→鏈路 GNN→格點回填→門控 CNN，逐對鏈路特徵，無 attention |
| `networks.transformer_network.network` | `patch_node_transformer_v1` | 新增地圖 patch + AP/client node tokens，2 個 Transformer blocks，精確格點 decoder |

`MODEL_ARCHITECTURE` 自動由入口決定，不需要再手動設定。錯誤入口會直接報錯，
不會悄悄退回預設模型。各個 `.network` 都提供相同的 `build_network()` 函式。

新雙向模型的結構、逐對欄位與前後比較開關，詳見
[gnn_cnn_bidirectional/README.md](networks/gnn_cnn_bidirectional/README.md)。

## 訓練與預測

訓練、單次預測、批次預測都使用 `networks/factory.py`。輸入仍是
`[map, nodes, adjacency, node_mask]`，輸出仍是 `[actor, critic]`。
Actor 是原始 H×W 格點分布，PPO 在同一個 actor 的 logits 上套用原有放置 mask。
CNN-only 不讀圖數值；GNN-only 只使用地圖尺寸而不讀地圖內容；Transformer 不使用
鄰接矩陣，而是以節點類型、座標與服務狀態建立 node tokens。這些資訊差異需在比較時交代。

每次 run 的 `config.json` 都記錄 `model_module`、`model_architecture`、`state_features`，以及 training
中的同一組設定。各模型的固定結構由版本 ID 識別；未來改層數或計算方式需更新版本。

- 未指定預測權重：從目前模型入口、特徵版本與環境皆相容的已完成 runs 選最新一次，優先用其 best model。
- 指定 `PREDICT_MODEL_PATH` / `MODEL_PATH`：按該 checkpoint 的快照建立模型，即使目前訓練選項已改變。
- 重組前、同一 SINR 環境的 v4 快照沒有 `model_module` 也可從架構 ID 推回入口。
- 舊 SNR 環境的模型仍不可混用；重組不會使物理環境不相容的模型變得相容。

直接執行 `python GNN_CNN_DRL_train.py` 會使用 config 的 `MODEL_MODULE`，
不再被主程式底部寫死的五模型迴圈覆蓋。`TRAIN_MODEL_MODULES=None` 表示只跑選定模型；
需要依序比較時，在 config 設定明確的入口列表，例如：

```python
TRAIN_MODEL_MODULES = [
    'networks.gnn_cnn_multiscale.network',
    'networks.gnn_cnn_bidirectional.network',
]
```

也可直接呼叫 `run_training()` 跑目前選定模型。列表各次訓練使用當時 config 的 LR、
episodes 等設定，每次建立獨立 run；完成或發生錯誤時還原原先 MODEL_MODULE。

批次圖表與 print 使用實際模型名稱。為相容既有分析程式，JSON/CSV 中的 `gnn_cnn`
方法 key 與 `paired_difference_gnn_minus_random` 保留，它們現在表示「所選模型」；
請搭配 `evaluation_config.json` 的 `model_label` 和 `model_module` 解讀。

## 輕量 CNN + GNN

全解析度 12-channel 3×3 卷積保留局部細節；1/4、1/8 尺度使用 24/32-channel
separable convolutions 與 dilation 取得較大範圍資訊，全域池化提供全圖摘要。
粗尺度特徵先壓縮再放回原始地圖，最後與原始 9 個 state channels 融合。

GNN 使用兩輪 32-channel 鄰居聚合，每輪套用有效節點 mask。節點 embedding 投影到
8 channels，按原本精確座標 scatter 回地圖；AP 與 client 各自 8 channels，共 16。
同一格的節點加總，padding 不貢獻。另將 graph summary 投影成 16 channels，廣播到候選格點。
融合 CNN、節點圖、全域圖摘要與原始 raster，再用小型卷積產生 Actor/Critic。

這裡沒有 query/key/softmax attention，也沒有每個候選格點逐一與每個節點配對。
它保留精確 AP/client 位置與殘餘需求，但不保證其學習能力等同完整 attention 模型。
速度與成果需分別量測，不能把少參數直接等同更高吞吐或更佳部署。

## 提早融合與 SINR 缺口輸入

預設 `networks.gnn_cnn_multiscale.network` 保留 2 輪 32-channel GNN，以及每種節點 8-channel 的格點投影。AP/client 格點特徵合計 16 channels，先與原始 9-channel raster 融合成 25 channels，再進入原本的輕量 local／1/4／1/8／dilated／global CNN 路徑。最後仍融合精確 node fields、原始 raster 與 graph summary。沒有新增 attention，也沒有把 1/4 或 1/8 特徵當作最終動作格點；actor 仍輸出原始 H×W。

`STATE_FEATURE_VERSION` 與模型入口分開控制：

| 特徵版本 | CNN 通道 | Node 欄位 | 用途 |
| --- | ---: | ---: | --- |
| `residual_demand_v1` | 9 | 15 | 原始 residual-demand 特徵，舊快照缺省值 |
| `sinr_gap_v2` | 9 | 21 | 原有 15 欄位完全保留，增加下列 6 個 client 欄位 |
| `link_relation_v3` | 9 | `21+8×MAX_NODES` | 新雙向模型：原有 21 欄位＋結構化逐對鏈路資料 |
| `sinr_margin_v4` | 9 | 35 | 新預設：AP 負載／干擾／距離與 client 需求 SINR 餘裕 |
| `link_margin_v5` | 9 | `35+8×MAX_NODES` | 雙向模型：v4 core＋原有 8 維逐對 AP/client 鏈路 |

| Node 索引 | 欄位 | 編碼 |
| --- | --- | --- |
| 15 | 最佳 Mesh 候選 SINR | `(SINR+40)/80`，clip [0,1]；保留未達接入門檻的候選 |
| 16 | 候選有效 | 有有限 SINR 的 Mesh 候選為 1；沒有 AP／有效候選為 0 |
| 17 | 接入 SINR 缺口 | `max(access_threshold-best_candidate_SINR,0)/ACCESS_SINR_GAP_SCALE_DB`，clip [0,1] |
| 18 | Demand 達標 SINR 缺口 | 實際 RU／時間配置可滿足需求時，`max(required_SINR-current_SINR,0)/DEMAND_SINR_GAP_SCALE_DB`，clip [0,1] |
| 19 | Demand 資源狀態已知 | 有實際 RU 與正的時間比例，或 demand=0 時為 1 |
| 20 | 資源可滿足 demand | 已知且至少一個支援 MCS 可滿足完整原始 demand 時為 1 |

AP 與 padding 的新增欄位保持零；這六項是 client 特徵。原始 demand 與剩餘 throughput demand 仍各只有一份 client 狀態，不會為每個 AP 重複建立。sinr_gap_v2 使用最佳 Mesh 候選摘要，沒有新增逐對 AP/client 距離矩陣或改變實際圖的連線；link_relation_v3 額外提供的資料請見新模型 README。

沒有分配 RU：欄位 19/20 為 0/0；RU 最高 MCS 仍不夠：1/0；可用資源足夠：1/1。未知或資源不足時欄位 18 以 0 作占位，不能忽略旗標將它解讀成已達標。零 demand 的 18/19/20 為 0/1/1，不會出現除零或無限大。

需求 SINR 透過既有 `calculate_link_capacity` 與 `MCS_TABLE` 推算，使用當次或已保存的 channel config、MAC efficiency、RU、時間比例，並套用 allocator 相同的 1e-9 demand tolerance。門檻不是固定寫成 23/37 dB。每次 state 更新會重新讀取目前候選與分配結果；不為尚未關聯的 client 虛構 RU。程式位於 `training_method/Client_gap_features.py`，不修改環境計算。

舊快照沒有特徵版本時自動使用 15 維；新快照同時記錄模型與 state 維度，遇到衝突會在載入權重前報錯。明確指定舊 SINR checkpoint 可繼續預測；自動最新模型只選目前入口及特徵版本相符者，因此新預設需要先訓練新模型。舊權重不能直接載入新融合架構。

兩因素消融可設定以下四組，使用相同資料、LR、gamma、reward 及無線設定：

| 組別 | MODEL_MODULE | STATE_FEATURE_VERSION |
| --- | --- | --- |
| 原版 | `networks.gnn_cnn_network.network` | `residual_demand_v1` |
| 只改融合 | `networks.gnn_cnn_multiscale.network` | `residual_demand_v1` |
| 只加特徵 | `networks.gnn_cnn_network.network` | `sinr_gap_v2` |
| 兩項一起 | `networks.gnn_cnn_multiscale.network` | `sinr_gap_v2` |

## Transformer

採用 patch token 的概念，為本任務設計小型 Transformer，不是直接重現原始 ViT 分類器：

1. 16×16、stride 16、SAME padding 的 patch embedding，維度 64。
2. 加入二維 patch 位置 embedding；AP/client 的 15／21 維 state（依特徵版本）投影成 64 維 node tokens。
3. 兩個 pre-norm Transformer blocks，各 4 heads、每 head 16 維、FFN 128→64。
4. Key mask 排除 padding nodes；沒有真實 AP 或 client 時仍有 patch tokens。
5. Patch 特徵還原為 H×W，結合局部卷積與原始 raster，保留精確格點輸出；Critic 用 masked token pooling。

200×200 時為 13×13 = 169 個 patch tokens；MAX_NODES=64 時最多 233 個 tokens，
避免直接對 40,000 個格點建立 self-attention。沒有 dropout，以免採樣與 PPO 計算
behavior probability 時引入不同的隨機網路。較大地圖的 token 數仍會增加，注意平方級 attention 成本。

參考：[ViT 論文](https://arxiv.org/abs/2010.11929)、
[TensorFlow MultiHeadAttention](https://www.tensorflow.org/api_docs/python/tf/keras/layers/MultiHeadAttention)。

## 比較方式與相容性

這七種是架構比較模型；目前 CNN-only 與 lightweight CNN/GNN 的 backbone 並不相同，
所以不能把它們的差異直接歸因於「是否加入 GNN」或「是否加入 attention」。若要嚴格做
單一元件消融，應額外固定相同 backbone、寬度、訓練設定與輸入資訊，只切換待消融元件。
比較時記錄參數量、每 rollout 時間、總 optimizer updates、KL 提早停止、同一組測試情境
的 coverage / throughput satisfaction / connectivity，並使用多個訓練 seeds。

`training_method/` 的舊網路檔案保留為很短的相容匯入，實際實作都在 `networks/`。
自訂 layers 的 `APPlacement` 註冊名稱保持不變。不要在舊相容檔案繼續編輯架構。
新增模型時建立資料夾與 `network.py`，實作同一介面，並在 `networks/catalog.py` 登記唯一版本。

測試：

```powershell
python diagnostics/run_v4_tests.py
```

若沒有上傳 diagnostics，可在相同依賴環境執行 `python -m unittest discover -s tests`；
Windows/CuPy 的測試環境設定可參考測試 runner。這些測試不會啟動 2000 episodes 訓練。
