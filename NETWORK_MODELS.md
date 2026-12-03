# 模型選擇與消融實驗

訓練模型入口在 `config.py` 的 `MODEL_MODULE` 設定。預設使用提早融合的輕量
CNN + GNN；輸入資訊由獨立的 `STATE_FEATURE_VERSION` 設定。保留原有架構入口與
舊版 15 維狀態編碼，PPO、reward、AP–AP SNR、AP–client SINR 與 OFDMA 規則不變。

## 選擇模型

```python
# config.py：選一個入口，然後重新啟動訓練程式。
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'
STATE_FEATURE_VERSION = 'interference_pairs_v6'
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

上表為 v1–v6 的歷史架構 ID；v7 會在各 ID 後加上 `_resources_v7`，明確區分新輸入與新編碼方式。
`MODEL_ARCHITECTURE` 自動由入口及特徵版本決定，不需要再手動設定。錯誤入口會直接報錯，
不會悄悄退回預設模型。各個 `.network` 都提供相同的 `build_network()` 函式。

新雙向模型的結構、逐對欄位與前後比較開關，詳見
[gnn_cnn_bidirectional/README.md](networks/gnn_cnn_bidirectional/README.md)。

## 訓練與預測

訓練、單次預測、批次預測都使用 `networks/factory.py`。輸入仍是
`[map, nodes, adjacency, node_mask]`，輸出仍是 `[actor, critic]`。
Actor 是原始 H×W 格點分布，PPO 在同一個 actor 的 logits 上套用原有放置 mask。
v1–v6 的 CNN-only 不讀節點資料、GNN-only 不讀地圖內容、Transformer 不讀鄰接矩陣。
v7 三者都接入這些資料；各自的編碼方式及比較限制見下面「資源壓力輸入」。

每次 run 的 `config.json` 都記錄 `model_module`、`model_architecture`、`state_features`，以及 training
中的同一組設定。結構由版本 ID 識別，隱藏通道另記錄在 `network_settings`；未來改層數或計算方式需更新版本。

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

## 2026-11-26：精簡輸入與消融一致性

目前 `STATE_FEATURE_VERSION='interference_pairs_v6'`，恢復11/22的原始特徵：
9個raster通道、36個核心欄位、每個AP/client配對10欄；`MAX_NODES=64`時節點為676維。
不更改目前objective、load算法、13dB門檻、OFDMA、LR、gamma或PPO設定。
原v7的22個額外核心欄位及16個額外raster通道仍可透過版本選擇啟用。

所有消融架構均取得同一組map/nodes/adjacency/mask。純CNN沿用節點與鄰接row投影，
純GNN沿用地圖patch與精確格點輸入，Transformer沿用節點鄰接row；這些接法不再只限25通道。
多尺度及雙向CNN+GNN的精簡輸入接法維持原有邏輯。原始資訊相同，不代表各架構的投影或池化無損。

為區分歷史上忽略部分輸入的9通道baseline，新CNN/GNN/Transformer的架構ID加上
`_shared_inputs_v6`；舊快照仍依原ID重建，原v7快照也保持相容。
模型路徑與批次模型清單仍在config原位置設定，不需要額外開關。

後續變更特徵時，須同步檢查所有架構對原始資訊的存取，不能只改CNN+GNN。

## 通道維度與批次比較

七個模型的主要 CNN filters、GNN Dense、格點投影、融合及 critic 寬度已整理到
`config.py`。各 builder 在建立模型當下讀取設定，同一個 Python process 修改 config
後再次呼叫 `run_training()`，也會使用新寬度，不必重新 import。tuple 的長度固定，
只改通道、不改層數。預設值保持原架構與權重形狀。

輕量 `gnn_cnn_network`、`gnn_cnn_multiscale`、`gnn_cnn_bidirectional`：

| 設定 | 預設 | 控制位置 |
| --- | --- | --- |
| `CNN_LITE_CHANNELS` | `(12,24,32,8,12,16)` | local、coarse、dilated context、global、restore、output |
| `GNN_LITE_CHANNELS` | `(32,32,32)` | node embedding、第一與第二輪訊息層；雙向 residual 模型三值必須相等 |
| `GNN_PAIR_CHANNELS` | `8` | AP 幾何與逐對干擾的 MLP；雙向模型使用自己的 link GNN，此項不適用 |
| `GNN_SPATIAL_CHANNELS` | `8` | **每個節點**回填格點的投影維度，AP/client 各一組 |
| `GNN_GLOBAL_CHANNELS` | `16` | lite / multiscale 的圖摘要投影 |
| `FUSION_CHANNELS` | `16` | 融合後 CNN 通道 |
| `CRITIC_HIDDEN_UNITS` | `(64,32)` | value head；也供 Transformer 使用 |
| `BIDIRECTIONAL_CONTEXT_CHANNELS` | `(16,24,12,8)` | 雙向 relation local、coarse、restore、global；gate/context 自動跟隨 CNN output 寬度 |

例如 multiscale 的 `GNN_SPATIAL_CHANNELS=16`：每個節點從 GNN hidden 投影成
16 維，AP/client 各 16 個格點通道，加上原始 9 個通道，early CNN 輸入為
`9+2×16=41`。這些是學到的隱藏維度，**不會新增 SINR 餘裕等語意欄位**，
也不改 node state 的欄位數。`GNN_PAIR_CHANNELS`、`GNN_LITE_CHANNELS` 與
`GNN_SPATIAL_CHANNELS` 是不同階段的壓縮，可獨立比較。

CNN-only 用 `CNN_ONLY_CHANNELS`；GNN-only 用 `GNN_ONLY_*`；完整 attention 用
`ATTENTION_*`；Transformer 用 `TRANSFORMER_WIDTH/HEADS/CNN_CHANNELS`。
CNN/GNN-only 與完整 attention 的 value head 用 `BASELINE_CRITIC_UNITS`。
GNN-only、完整 attention、Transformer 的逐對特徵編碼也使用 `GNN_PAIR_CHANNELS`。
不使用某分支的模型不會因該分支設定改變而增加參數。

先固定主模型，只比較格點投影的 8 / 16 / 32 維：

```python
# config.py
MODEL_MODULE = 'networks.gnn_cnn_multiscale.network'
TRAIN_MODEL_MODULES = None
TRAIN_NETWORK_VARIANTS = [
    {'name': 'spatial8',  'GNN_SPATIAL_CHANNELS': 8},
    {'name': 'spatial16', 'GNN_SPATIAL_CHANNELS': 16},
    {'name': 'spatial32', 'GNN_SPATIAL_CHANNELS': 32},
]
```

然後執行 `python GNN_CNN_DRL_train.py`。每一組以原本 config 為基礎，只有該組
列出的欄位被覆寫，不繼承上一組的覆寫。也能在一組中同時覆寫 CNN / GNN / fusion；
使用 comprehension 產生組合即可：

```python
TRAIN_NETWORK_VARIANTS = [
    {'name': f'gnn{g}_spatial{s}', 'GNN_LITE_CHANNELS': (g,g,g),
     'GNN_SPATIAL_CHANNELS': s}
    for g in (32, 64) for s in (8, 16, 32)
]
```

若同時填 `TRAIN_MODEL_MODULES`，會執行「模型數 × 維度組數」次獨立訓練。
只測主模型時請用 `TRAIN_MODEL_MODULES=None`；不適用的欄位不會影響其他模型，
例如單改 `GNN_SPATIAL_CHANNELS` 對 CNN-only 無效。全部組合先驗證再開始，
完成或例外時還原原先模型、寬度與標籤。`run_training()` 只跑當下 config，
不會展開列表，方便既有 LR / gamma 腳本繼續使用。

每組有獨立 run，`config.json` 保存 `network_variant`、完整 `network_settings`
與 training 設定，開頭印出 variant 和參數量。predict 與 batch report 也記錄維度。
推論依 checkpoint 快照重建；沒有新寬度欄位的舊快照使用當時固定的預設值，
不讀目前 config 的寬度。自動選最新模型仍按入口、state、環境篩選，**不按目前寬度篩選**；
比較特定組合請明確指定該 run 的 model path。

維度較大不保證成效更好，也會增加記憶體與時間。比較時固定 validation 情境、
LR、reward、訓練預算和 seed，並用多個訓練 seeds 重複；以相同測試情境的 objective、
satisfaction、coverage 與時間比較，不能只挑 training reward 最高者。

## 輕量 CNN + GNN（預設通道）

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
| `sinr_margin_v4` | 9 | 35 | 原有 AP 負載／干擾摘要／距離與 client 需求 SINR 餘裕 |
| `link_margin_v5` | 9 | `35+8×MAX_NODES` | 雙向模型：v4 core＋原有 8 維逐對 AP/client 鏈路 |
| `interference_pairs_v6` | 9 | `36+10×MAX_NODES` | 新預設：逐對已放置 AP→所有 client 的干擾關係；不試放、不改 objective |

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

## 逐對干擾輸入（v6，2026-11-21）

2026-11-22：本節輸入與網路實作維持不變，僅將第五項reward由SINR餘裕替換為
放置造成的SINR損失；見 `TRAINING_GUIDE.md`。下面「不改objective」是指v6特徵本身。

保持既有模型入口、9 個 raster 通道、35 個原有節點欄位、Mesh adjacency、PPO、
SINR/MCS/RU/throughput 計算與五項 objective 完全相同。新增資料取自目前已放置 AP 的
`client_links`，不試放、不預測未來 AP，也不重新呼叫 channel simulator。

`STATE_FEATURE_VERSION='interference_pairs_v6'`：第35欄（zero-based）是 client 參考 AP
的 SINR，採 `(SINR+40)/80` 而不截斷；未知時為0，需配合逐對 reference_known 旗標。
前35欄與v4相同。之後每個 node slot 保存10欄配對資料，MAX_NODES=64 時共676維。
AP與client兩個方向記錄相同的 AP→client 下行觀測，不代表上行SINR。
AP–AP、client–client、缺失量測與padding的配對欄位皆為0。

| 配對欄位（zero-based） | 意義／編碼 |
| --- | --- |
|0 known|此已放置 AP→client 有有限 RSSI/SINR 觀測|
|1 rssi|`(RSSI_dBm+100)/80`，不截斷，保留低於−100 dBm的差異|
|2 candidate_sinr|假設這顆已放置AP是desired的當前SINR；`(SINR_dB+40)/80`，不截斷|
|3 in_mesh|AP是否在目前服務Mesh|
|4 eligible|此AP是否同時符合Mesh及接入SINR要求|
|5 serving|是否為client目前實際關聯AP|
|6 reference|是否為干擾分析的參考AP|
|7 reference_known|client是否有有效參考AP|
|8 interference_share|若非參考AP，`P_i/(N+I)`，功率以mW計；參考AP為0|
|9 sinr_loss|若只扣掉該非參考AP干擾，SINR可改善的dB／INTERFERENCE_LOSS_SCALE_DB；參考AP為0|

參考AP優先使用實際服務AP；未關聯client則使用最高SINR的已放置Mesh AP，即使低於門檻。
這只是明確標記的參考，serving仍為0，不虛構關聯、RU或demand所需SINR。
沒有有效參考時仍保留有限配對的接收功率／候選SINR，但share/loss與reference_known為0。
零需求client、未關聯client、未達門檻鏈路、空載AP與非Mesh AP的有限觀測均保留。

每次實際放置後，沿用環境重算的所有AP/client鏈路重建配對；線性功率分別加總，
不從巨大總功率扣除訊號，避免消去弱干擾。個別loss不能當成可線性相加的總損失。

GNN、輕量／多尺度CNN+GNN、attention與Transformer先以共享8維MLP處理
`[自身36欄, 對方36欄, 逐對10欄, 相對公尺座標, 距離]`，再做有效配對的mean/max pooling。
因此在聚合前已結合「對哪個client造成多少損失」與該client的demand、RU、所需SINR及餘裕，
不把原始干擾先平均，也不把AP編號當成具有數值意義的feature。
保留原有AP幾何編碼；多尺度版本後續仍是兩輪GNN→精確格點回填→原有CNN。
成本為節點對 O(N²)，不新增格點×節點attention。

雙向版本直接將這10欄送入原有兩輪pair-conditioned residual message layer；
所有有限AP/client觀測都能參與推理，即使沒有實際關聯邊。推理不改physical adjacency。
v6明確啟用逐對資料；BIDIRECTIONAL_LINK_FEATURES只控制舊v2/v4自動升級，不關閉v6。
CNN-only仍只讀raster，不會利用新增節點資料；此資訊差異必須在比較時說明。

2026-11-21特徵實驗的五項權重為 `0.20/0.45/0.10/0.15/0.10`，當時第五項是SINR餘裕。
先比較相同模型入口的v4與v6，保持seed、地圖/client、reward與PPO設定相同；v6比較同時包含
逐對資料及其必要的編碼器，不應把改善單獨歸因於某一欄。若之後測干擾objective，再另開實驗。

新訓練快照保存v6與676維（或當次MAX_NODES對應的維度）；自動最新模型只選相容版本，
所以需要重新訓練。明確指定舊v1–v5的checkpoint仍按舊快照重建，不改寫舊模型與報表。
回到 `STATE_FEATURE_VERSION='sinr_margin_v4'` 可重跑原35維基準；雙向模型沿用原自動v5規則。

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

## 資源壓力輸入（v7，2026-11-24）

啟用 `STATE_FEATURE_VERSION='resource_pressure_v7'` 時，所有模型使用同一個 `build_state`，
包含25個 raster 通道、58個節點核心欄位及每個 node slot 的10個逐對觀測欄位。
`MAX_NODES=64` 時 nodes 為 `(64,698)`。前9個 raster 通道、前36個核心欄位及10欄配對的
內容與v6一致；配對起點由36移至58。padding節點與缺失配對維持0。

新增特徵詢問的是「目前這台 AP 多服務一位正需求 client，既有 clients 的 RU/時間份額
會如何改變」。它使用與實際 OFDMA 分配相同的 `equal_ru_resource`，再用既有MCS表查詢
**原始 demand** 所需的最低SINR。固定當前SINR、服務AP及其他條件，不試放新AP、不模擬
未來干擾或關聯，也不將這些假設分配套回實際網路。每次實際放置後，狀態都重新建立。

目前80MHz、1 stream、MAC效率0.7、GI0.8μs下，100Mbps需求的例子：

| AP正需求服務人數 | RU | 需要的SINR | 最高有效速率 |
|---|---|---|---|
|1|996|13dB|420.34Mbps|
|2|484|23dB|200.74Mbps|
|3–4|242|37dB|100.37Mbps|
|5–8|106|無可達MCS|43.75Mbps|

這是本專案的簡化速率表，門檻並非所有Wi-Fi設備的通用實測值。
未關聯client沒有實際RU，因此不虛構 demand SINR；保留既有最佳候選SINR、接入缺口與
每對AP/client觀測。零需求client不佔active資源，也不列入多一人風險統計。

新增核心欄位（zero-based）：

|欄位|AP節點|client節點|
|---|---|---|
|36|active人數 / AP_CLIENT_COUNT_SCALE|0|
|37–40|多一人後RU data share、時間份額、資源已知旗標、最高速率/reference|0|
|41–43|既有clients的最小可計算餘裕、餘裕已知旗標、需求不可達比例|0|
|44|目前RU share減去多一人RU share，取正值|0|
|45–48|0|多一人後所需SINR、帶正負號餘裕、資源已知、需求可達旗標|
|49–51|0|多一人後SINR缺口、RU data share、時間份額|
|52–53|0|目前／多一人後最高速率仍不足的比例 `max(1-Tmax/demand,0)`|
|54|0|固定目前AP/RU/時間，消除干擾可恢復的已截於demand的throughput / demand|
|55–56|0|目前服務鏈路SNR、SNR−SINR干擾損失|
|57|多一人後最高有效速率下降比例|0|

所需SINR及餘裕除以 `SINR_MARGIN_FEATURE_SCALE_DB`；缺口除以
`DEMAND_SINR_GAP_SCALE_DB` 並截至[0,1]；干擾損失除以 `INTERFERENCE_LOSS_SCALE_DB`。
未知或需求不可達時，目標／餘裕／SINR缺口以0加明確旗標表示，絕不以無限大代替。
AP最小餘裕只取可計算的clients，需同時讀取不可達比例，不能單靠最小餘裕判斷健康。
SNR僅作診斷特徵；實際AP-client關聯、MCS及throughput仍全部使用SINR。

新增 raster 通道（zero-based）：

|通道|內容|
|---|---|
|9–13|client目前demand SINR缺口、帶正負號餘裕、資源已知、需求可達、可恢復throughput比例|
|14–20|AP active人數、目前RU share、多一人RU share、不可達比例、最小餘裕、餘裕已知、最高速率損失|
|21–22|client目前SINR缺口的1m、3m Gaussian密度|
|23–24|AP負載壓力的1m、3m Gaussian密度|

精確通道只寫在實際格點，AP與client原有佔位通道仍保留。密度沿用
`CLIENT_DENSITY_SIGMAS_METERS`，在物理距離上擴散，使用固定 `sum/(1+sum)` 縮放，
不使用每張圖的最大值，不將牆體當成Gaussian傳播衰減。AP壓力是
`max(需求不可達比例, clip(-多一人後最小餘裕,0,1))`。

各架構的v7接法：

|模型|輸入方式|
|---|---|
|CNN|完整節點＋遮罩後的鄰接row，逐節點Dense投影為CNN_NODE_CHANNELS，再分AP/client回填精確格點，與25通道一起卷積；沒有GNN或attention|
|GNN|AP/client節點讀取核心／逐對觀測及當地raster；地圖用GNN_GRID_PATCH_SIZE平均池化建立patch節點，四鄰接＋self edge，各實體連至所在patch；兩輪message passing後回填格點，結合原始raster做逐點Dense解碼；實體與patch分別池化後融合，避免少數clients被大量patch稀釋；沒有Conv2D|
|輕量／多尺度CNN+GNN|既有雙分支、節點回填與融合方式保留，自動讀取25通道及58欄核心|
|雙向CNN+GNN|58欄核心＋10欄逐對觀測送入原有兩輪residual link message及空間回填|
|完整attention|既有AP/client attention保留，讀取擴充狀態|
|Transformer|25通道patch/local/raw路徑，58欄核心及逐對觀測編碼成node tokens，另外接入遮罩後鄰接row|

各模型可取得相同的原始資訊來源，但投影、池化、寬度、感受野及參數量不同，不能宣稱
資訊無損或完全等價。CNN/Transformer的固定slot鄰接row編碼也會依賴節點順序；環境維持
AP放置順序、接著client的既有排序。純GNN的patch平均會壓縮細部牆體，原始raster與精確
節點取樣／回填則保留局部資訊。這是架構比較，不是固定backbone的單一元件消融。

`MODEL_MODULE`、`TRAIN_MODEL_MODULES` 及既有寬度實驗迴圈照常使用；新增
`CNN_NODE_CHANNELS=16`、`GNN_GRID_PATCH_SIZE=16` 也會存進快照。
v7需要重新訓練；明確指定舊checkpoint會依舊快照重建v1–v6路徑及原寬度，舊權重不改寫。
自動選最新模型只選目前相容版本。若要重跑舊基準，可設定
`STATE_FEATURE_VERSION='interference_pairs_v6'`。reward、objective權重、PPO及物理規則未改。

記憶體比較：200×200的float32 raster由每筆1.44MB增為4MB；160筆rollout的raster本身約640MB，
不含節點、模型與梯度。節點投影在網路內才回填，不將698欄全部展開為格點通道。
新增編碼不使用格點×節點attention；原完整attention模型仍保留原有計算成本。
