# PPO-Clip 訓練與最佳模型

目前 AP-AP 使用 SNR、AP-client 使用 SINR；新環境與重新訓練要求見 [SINR_MODEL.md](SINR_MODEL.md)。
以下 PPO 流程不變，舊 SNR 模型不能直接當成新環境模型載入。

目前預設模型入口為 `networks.gnn_cnn_multiscale.network`，輸入版本為
`interference_pairs_v6`：原35欄加上參考SINR及逐對AP→client干擾，MAX_NODES=64時為676維。
第五項已替換為AP放置造成的SINR損失，輸入與網路不變；配對特徵與版本比較見 `NETWORK_MODELS.md`。
切回 `sinr_margin_v4` 可重跑原35維基準。新輸入需要重新訓練；指定舊checkpoint仍依其快照重建。

在專案目錄執行 `python GNN_CNN_DRL_train.py`。主要設定都在 `config.py`：

CNN/GNN 隱藏通道、投影與融合維度也集中在 config。`TRAIN_NETWORK_VARIANTS=None`
使用當前寬度，填命名覆寫列表則與 `TRAIN_MODEL_MODULES` 交叉訓練，每次獨立存檔；
只比較主模型時將 `TRAIN_MODEL_MODULES=None`。範例見
[通道維度與批次比較](NETWORK_MODELS.md#通道維度與批次比較)。`run_training()` 仍只跑一組，
不改既有 LR/gamma 迴圈呼叫方式。這次只參數化寬度，PPO 與環境計算不變。

| 設定 | 預設 | 意義 |
| --- | --- | --- |
| `ROLLOUT_EPISODES` | `32` | 一批 rollout 的完整 episodes 數；最後不足一批仍訓練。 |
| `PPO_MINIBATCH_SIZE` | `40` | 一次 Adam 更新使用的 transitions 數；最後不足一批仍更新。 |
| `PPO_EPOCHS` | `5` | 同一批 rollout 重複訓練幾輪，每輪可重新打亂。 |
| `PPO_CLIP_EPSILON` | `0.2` | PPO surrogate objective 的機率比 clipping 區間為 `[0.8, 1.2]`。 |
| `GAE_LAMBDA` | `0.95` | GAE 的時間加權係數；1 對應完整 episode 的 Monte Carlo return 減 value。 |
| `GAMMA` | `0.99` | 未來 reward 的折扣率。 |
| `LR` | `0.0001` | Adam learning rate。 |
| `PPO_ENTROPY_COEF` | `0.01` | 探索用的 entropy bonus 係數；0 關閉。 |
| `PPO_VALUE_CLIP_EPSILON` | `None` | 預設使用一般 value MSE；設定正數可開啟相對舊 value 的 clipping。 |
| `PPO_TARGET_KL` | `None` | 預設跑滿 epochs；設定正數時，mini-batch approximate KL 超過其 1.5 倍即停止後續更新。 |
| `PPO_SHUFFLE_MINIBATCHES` | `True` | 每個 epoch 重新打亂 transitions；False 可用於除錯。 |
| `PPO_ADAM_EPSILON` | `1e-5` | Adam 的數值穩定常數。 |
| `CRITIC_LOSS_WEIGHT` | `0.5` | Value MSE 的權重。 |
| `GRADIENT_CLIP_NORM` | `1.0` | 每個 PPO mini-batch 累積梯度後的 global norm 上限。 |
| `TRAIN_MICROBATCH_SIZE` | `2` | 每次前後向計算的 transitions 數，累積至 mini-batch 後更新；較小值節省 activation 記憶體。 |
| `NORMALIZE_ADVANTAGES` | `True` | 整批 rollout 的 actor advantage 正規化一次，各 epochs 共用。 |
| `VALIDATION_INTERVAL` | `100` | 到達此間隔後，在下一個完整更新邊界執行驗證；最後一定驗證。 |
| `VALIDATION_EPISODES` | `20` | 每次驗證使用完全相同的地圖、client 位置與 demand 情境。 |
| `VALIDATION_RANDOM_SEED` | `20261030` | 控制驗證地圖切分與固定 clients，獨立於訓練亂數。 |
| `VALIDATION_MAP_DIR` | `None` | 可指定獨立驗證地圖資料夾；不得與訓練地圖路徑重疊。 |
| `VALIDATION_MAP_FRACTION` | `0.2` | 未指定驗證資料夾時保留的地圖比例，向上取整，至少留一張訓練地圖。 |
| `BEST_MODEL_FILENAME` | `'best_model.keras'` | 此次訓練驗證分數最高的模型。 |

例如 5 顆 AP、`ROLLOUT_EPISODES = 32`，每批有 160 transitions。以每個 mini-batch 40 筆、5 epochs 計算，每批有 `160 / 40 × 5 = 20` 次 Adam 更新。`TRAIN_MICROBATCH_SIZE = 2` 表示每次只前後向計算 2 筆，累積 20 個小批梯度後做一次 Adam 更新。梯度以該 mini-batch 實際筆數平均，最後一批不足 40 筆也正確加權；地圖大小不同時分開做前後向計算。收集完整 rollout 期間權重固定，完成所有 PPO epochs 後才收集下一批資料。

取樣當下保存 masked action log probability、critic value、位置 mask 與 terminal 標記。每個 episode 獨立計算 GAE，放完最後一顆 AP 時 terminal bootstrap 為 0，不會串接下一個 episode。GAE advantage、lambda-return target 與舊 log probability 在所有 PPO epochs 中固定。Actor 使用 PPO-Clip 的 `min(ratio × advantage, clipped_ratio × advantage)`；critic 使用 value MSE，並加入 entropy bonus。總 loss 為 `actor_loss + CRITIC_LOSS_WEIGHT × critic_loss - PPO_ENTROPY_COEF × entropy`。

`PPO_CLIP_EPSILON` 限制 surrogate objective 中機率比的獎勵誘因，並不保證所有 action 的機率比都留在該區間；也不同於 `GRADIENT_CLIP_NORM`。GAE 改變的是訓練用的 advantage/target；reward 數值與計算方式、channel model、SNR、Mesh、OFDMA、CNN/GNN 架構均沿用原設定。實驗快照的 `TRAINING_ALGORITHM` 為 `ppo_clip_v1`。

驗證和一般 predict 相同，使用合法位置中的 greedy argmax；不進行梯度更新。以目前 10 張地圖、預設比例為例，會固定保留 2 張驗證、8 張訓練。只有一張地圖時，改成在該圖上使用固定 clients，並在輸出及紀錄中標示：此結果無法衡量未見地圖的泛化能力。驗證資料用來挑模型，正式論文的最終測試應另外保留測試情境。

每個驗證情境放完所有 AP 後計分，再取情境平均：

`score = COVERAGE_REWARD_WEIGHT × coverage + THROUGHPUT_REWARD_WEIGHT × mean_satisfaction + CONNECTIVITY_REWARD_WEIGHT × mesh_connectivity + LOAD_BALANCE_REWARD_WEIGHT × load_balance - SINR_LOSS_REWARD_WEIGHT × sinr_loss_sum`

目前正向四項係數依序為 `0.20 / 0.50 / 0.10 / 0.20`，SINR loss 權重維持目前的 `0.00`。
暫停 Mesh 硬性部署連通限制，改由最大連通群比例作為 Mesh objective。
`mean_satisfaction` 是每位 client 的 `min(實際 throughput / demand, 1)` 平均；
`mesh_connectivity` 是最大連通 AP 群的 AP 數／已部署 AP 數；零 AP 時為 0。
`sinr_loss_sum=sum(H_t)`，不是最後一步H、不是ΔH，也不除以AP數。
正向四項上限合計1.0，不補常數或裁切驗證分數。沒有clients時throughput/load按0計，損失為0。
分數相同時保留較早模型；舊快照仍按保存的SINR餘裕權重計分。

## 第五項：AP放置造成的SINR損失（2026-11-22）

保護集合是放置前已關聯AP且原始demand>0的所有client，包含尚未達標者。
每次實際放置後，環境照常重算所有AP干擾、client關聯、SINR、MCS、RU與throughput。
比較放置前後「各自實際服務AP」的SINR，不凍結原關聯；換AP後SINR提升不扣分。

```
仍連線：h_u = min(max(SINR_before - SINR_after, 0) / SINR_LOSS_SCALE_DB, 1)
放置後斷線：h_u = 1（dB差無法定義，個別明細記null）
原本未連線、或demand=0：h_u = 0
H_t = sum(h_u) / 全部正需求client數（包含原本未連線者）
沒有正需求client、或第一顆AP前沒有連線：H_t = 0
r_t = 0.20ΔC + 0.50ΔS + 0.10ΔM + 0.20ΔL - SINR_LOSS_REWARD_WEIGHT H_t
```

`SINR_LOSS_REWARD_WEIGHT=0.00`、`SINR_LOSS_SCALE_DB=10.0`由config控制，現在只記錄診斷。
若明確設定損失權重0.1，例如10個正需求client中，1人的SINR下降5dB，H=0.05、額外reward=-0.005；
下降超過10dB或斷線，單人的H貢獻最多0.1、額外reward最多-0.01。
每個client先算損失再加總，SINR改善不抵銷其他client的損失；恢復連線不退還過去成本。
既有SINR餘裕仍作特徵／診斷，`SINR_MARGIN_REWARD_WEIGHT=0`，不可同時啟用兩個第五項。

這是學習避免破壞既有鏈路的偏好，不是候選位置試放、干擾功率加總、距離硬限制，
也不保證每次放置throughput都不下降。無法保護尚未連線者，仍由coverage與satisfaction提供服務誘因；
SINR未變但RU縮小的損失由satisfaction反映。這是路徑相關成本，可能影響部署順序。
PPO仍對未來reward折扣；驗證使用未折扣sum(H_t)，其他四項使用最終指標。

training_history保存每步`sinr_loss`、`sinr_loss_reward`、當前episode累積`sinr_loss_sum`、
`sinr_loss_protected_clients`與`sinr_loss_disconnected_clients`；訓練圖的SINR loss為每episode步驟平均。
rollout與mini-batch JSON保存各episode累積成本的平均`sinr_loss_sum`，終端同步列印。
validation_history保存各情境累積成本平均，best_validation_trials與batch trials另保存
`sinr_loss_history`（逐步逐client明細）。單次predict的明細在history[].reward_parts。
batch比較中此成本越低越好，paired difference為model-random，負值是改善。

## Mesh 比例目標與暫停硬性連通限制（2026-12-04）

目前 `REQUIRE_MESH_CONNECTIVITY=False`，允許部署孤立 AP；action mask 仍排除牆、
禁放區、AP/client占用位置，AP數量與AP–Client SINR限制不變。
`MESH_SNR_THRESHOLD_DB=13.0` 與 `MESH_INTERFERENCE_WEIGHT=0` 保持不變，
只有雙向 SNR 都達門檻才建立 Mesh edge，不降低門檻或補建連線。
最大連通群仍是服務 Mesh，孤立AP不會自動取得服務資格，但仍計入既有干擾模型。

`REWARD_OBJECTIVE_VERSION='soft_mesh_ratio_coverage_throughput_load_v4'` 使用
`M_t=最大連通群AP數/已部署AP數`（`M_0=0`），單步 Mesh reward 為 `0.1*(M_t-M_{t-1})`。
第一顆AP為0.1；加入孤立第二顆AP時為-0.05；補回連通可恢復分數。
未折扣累積 Mesh reward 為 `0.1*M_final`，驗證及選模用相同最終比例。
`conn`/`new_ap_connected` 仍是布林診斷，實際增量與加權貢獻另外記錄於
`mesh_connectivity_gain` / `connectivity_reward`，不拿是否加入原服務群當作比例。

以下硬限制行為保留給明確啟用的實驗或歷史快照：

`REQUIRE_MESH_CONNECTIVITY=True`：第一顆 AP 自行建立 Mesh；第 t 顆（t>=2）
只能放在至少與既有 Mesh 中一顆 AP 有合格雙向鏈路的位置。
限制為 `sum(e[t,j] for j in M[t-1]) >= 1`，不要求與所有 AP 直接連線。
鏈路仍使用既有 AP-AP SNR、RSSI 截斷範圍及 `MESH_SNR_THRESHOLD_DB`。
先將牆體／禁放區／AP及client占用位置遮罩與 Mesh 合法位置取交集，再抽樣或 argmax。
PPO 保存並重用此遮罩，不改動網路特徵、AP-client SINR、MCS、RU、throughput 或 PPO 算法。
沒有 Mesh 合法位置時明確報錯，不放寬限制、不自動重抽第一顆 AP 或縮減 AP 數。

硬性限制啟用時即使 `CONNECTIVITY_REWARD_WEIGHT` 設為正值，
仍不給 connectivity reward，也不加入驗證總分。第一顆的 `conn=1` 只是診斷指標。
Mesh connectivity、conn、鄰接矩陣與其他既有特徵／圖表均保留。
訓練、驗證、單次／批次預測和隨機對照都依該次快照使用相同限制。
舊快照沒有此參數時，明確指定舊模型仍重現當時的軟性連通及原有權重；
自動挑選最新模型會篩選與目前限制及 objective 版本一致的模型，需重新訓練才能取得新制模型。

驗證及一般 checkpoint 都在更新完成後執行。例如 rollout 間隔 32、驗證間隔 100，驗證在 EP 128、224、320 等完整 rollout 訓練完成後進行，而最後 EP 2000 一定驗證。因此印出的最佳 episode 是「已訓練至該 episode 的已驗證模型」，不代表逐一驗證了每個 episode。

每次訓練產生獨立的 `model/AP_MESH_OFDMA_...` 資料夾，內含：

- `best_model.keras`：驗證分數提升時立即儲存，後續較差模型不會取代它。
- `model.keras`：最後一次更新後的模型。
- `config.json`：設定快照、最佳 episode、指標與檔案位置。
- `validation_scenarios.json`：訓練／驗證地圖清單、固定 client 位置與需求。
- `validation_history.json`、`.csv`、`.png`：各次驗證的最終部署指標與曲線。
- `best_validation_trials.json`：最佳模型的各驗證情境 AP 座標、連線與 client throughput。
- `update_history.json`：每個 rollout 的 mean_loss、policy_loss、value_loss、mean_episode_reward、coverage_ratio、throughput_satisfaction、episodes、transitions、PPO epochs、實際 optimizer 更新數、梯度 norm、entropy、approximate KL、clip fraction 與 explained variance。
- `ppo_minibatch_history.json`：每次實際 Adam 更新前的 mini-batch loss、policy_loss、value_loss、KL、entropy、clip fraction、explained variance、梯度 norm 與所屬 epoch；也附上該 rollout 的 mean_episode_reward、coverage_ratio、throughput_satisfaction。保留原有 actor_loss、critic_loss 欄位，分別等於 policy_loss、value_loss。
- `training_history.npz`、`.png`：依原 episode／placement 順序保存的資料及圖表。Loss、entropy、KL、clip fraction 是該 rollout 所有 PPO 更新後再評估的數值；value 是取樣時的舊 value，return_target 是固定 GAE lambda-return。Reward 與 coverage 等部署指標仍是取樣當時的觀測。
- `checkpoints/`：依 `CHECKPOINT_INTERVAL` 保存的一般中間模型。

JSON 中的 `policy_loss` 與 `value_loss` 分開保存，皆為乘上 loss 係數前的數值。`mean_episode_reward` 是此 rollout 各 episode「所有 AP 步驟 reward 的未折扣總和」再取平均；`coverage_ratio` 是各 episode 放完全部 AP 的 coverage 平均；`throughput_satisfaction` 是各 episode 最終的平均 client demand 達成比例再取平均。後兩項以 0～1 儲存，例如 0.8 表示 80%。這些部署指標來自訓練取樣，mini-batch JSON 中同一 rollout 的各筆會附上相同的三個數值；它們不是 PPO epoch 更新後重新部署的結果，也不是固定驗證集的指標。最後不足一個完整 rollout 時，以實際收集的 episodes 計算。固定驗證結果仍在 `validation_history.json`。

訓練完成後會印出最佳驗證 episode、score、coverage、throughput satisfaction、mesh 比例，以及最佳／最終模型的完整路徑。這些摘要會先印出，再顯示可選的訓練圖表視窗。

每個 rollout 的終端摘要包含 `EV=...`（Explained Variance）：`1 - Var(target - predicted_value) / Var(target)`。Mini-batch 的 EV 使用更新前的實際 critic 輸出；整個 rollout 的 EV 使用完成所有 PPO 更新後的 critic。Target 皆為該 rollout 固定、未正規化的 GAE lambda-return。EV 在整個 mini-batch／rollout 上共同計算，不平均各 microbatch 的 EV。Target 變異數為 0（包含單筆資料）時無法定義，JSON 記為 `null`、終端顯示 `EV=N/A`。EV 接近 1 表示能解釋 target 的變化，0 表示無法降低殘差變異，負值表示殘差變異大於 target 變異；EV 不衡量固定偏差，需搭配 critic MSE 查看。終端仍以每個 rollout 摘要輸出，mini-batch 的詳細數值依 epoch 存於 JSON。

當 `PREDICT_MODEL_PATH = None`，單次及 batch predict 會從最新完成且架構相容的訓練資料夾選取 `best_model.keras`。舊的已完成訓練沒有 best 模型時，仍使用其最終模型。可透過明確設定模型路徑選擇 final 或中間 checkpoint。現有模型不會被本次程式修改重新訓練或重新評選。

PPO 的實作參考 [Schulman 等人的 PPO 原始論文](https://arxiv.org/abs/1707.06347)。`PPO_TARGET_KL` 與 value clipping 是可選控制項，預設皆關閉。固定驗證與最佳模型挑選維持原本 objective 權重；更換訓練演算法不會自動保證部署成果提升，需以相同評估情境比較。

# 模型入口

目前可在 `config.py` 的 `MODEL_MODULE` 選擇七種模型；預設為 `networks.gnn_cnn_multiscale.network`。
`STATE_FEATURE_VERSION = 'sinr_margin_v4'` 使用 35 維節點特徵；sinr_gap_v2 / residual_demand_v1 保留原有21/15維輸入。雙向入口自動升級為 link_margin_v5。
新架構需要重新訓練；指定舊 checkpoint 時，預測會依快照還原原有模型與特徵版本。
訓練、單次及批次預測皆經統一 factory。設定與比較方式見 [NETWORK_MODELS.md](NETWORK_MODELS.md)。
# 2026-12-08：資源負載版本的第四項 objective

`LOAD_BALANCE_MODE='resource_load'`：rho_i=sum(D_u/C_full_ui)，
E=sum(max(rho_i-LOAD_BALANCE_RESOURCE_THRESHOLD,0))，L=A*max(0,1-kappa*E)。
A是正需求client的連線比例，D_u為原始需求，C_full_ui為目前SINR下的
`access_capacity_mbps`（MAC效率後的完整頻寬容量；不是分配RU後容量或已達成throughput）。
門檻預設1.0，`LOAD_BALANCE_RESOURCE_KAPPA=0.4`直接乘E，吸收原本0.2×2.0的係數；
新舊超載量單位不同，此設定不保證相同分數或相同懲罰強度分布。
未連線client仍進入A的分母；零需求不計，已連線但零容量視為無限負載，正kappa時L=0。
kappa=0時只回傳A。這是近似負載，不能保證離散RU配置滿足demand。
reward仍使用原權重乘上L的正負增量；coverage、satisfaction、Mesh、特徵、RU與PPO均不變。
新objective版本為`soft_mesh_ratio_resource_load_v5`；舊快照缺模式時保留人數算法。
新config不會自動改變已啟動的Python程序；需啟動新的訓練程序套用。

# 2026-11-18：第四個 objective — load balance（原四項實驗）

當時四項權重為 `0.20 coverage + 0.55 throughput satisfaction + 0.10 mesh + 0.15 load_balance`；2026-11-19起的新預設為上述五項，直接加權。

`L = sum_i min(n_i, LOAD_BALANCE_CLIENT_CAP) / U`；預設cap=2，n_i只計正需求且已關聯的clients，U包含所有正需求clients（含未關聯者）。無正需求時reward按L=0；報表按未定義None。

逐步reward新增 `0.15 * (L_after - L_before)`，保留正負增量，避免相同負載重複領分。coverage/satisfaction原有增量與mesh join規則不變；GAMMA仍會折扣後續獎勵。最佳checkpoint用四項最終指標加權評分。

load balance分數與增量存入training_history；rollout/minibatch紀錄、驗證與batch報表也記錄load balance。舊checkpoint沒有load權重時沿用其保存的三項權重，預設load權重0，不回寫原紀錄。

此分數不限制AP只能服務2人、不改SINR或RU；其他AP/client預算下可能無法達1，需按實驗需求設定cap。新objective的效果需要重新訓練驗證。

## 2026-11-25：第四項改為可調超載扣分

新訓練預設 `LOAD_BALANCE_OVERLOAD_STRENGTH=1.0`，`LOAD_BALANCE_CLIENT_CAP=2`。
令正需求client總數為U，已連線者為A，AP i的正需求服務人數為n_i：

```text
E = sum_i max(n_i - LOAD_BALANCE_CLIENT_CAP, 0)
L = (A/U) * max(0, 1 - 0.2 * LOAD_BALANCE_OVERLOAD_STRENGTH * E)
```

沒有正需求client時，reward用0、報表用None。零需求client不佔人數，未連線client保留在U。
以下例子假設全員連線；兩台各3人與一台4人都算超額2人，不是每台AP各自算分再平均。

|超載情況（其他AP均不超過2人）|參數1|參數2|
|---|---|---|
|沒有超載|1.0|1.0|
|一台AP連3人|0.8|0.6|
|一台AP連4人，或兩台各連3人|0.6|0.2|
|一台AP連5人|0.4|0.0|

若只有80%正需求client連線且超額1人，參數1時L=0.8×0.8=0.64。
可填非負小數；0表示只用連線率，None表示重跑歷史capped-association算法。
這是對超額人數的偏好，並未強制限制每AP連線數；較大參數會提高避免超載的取捨。
尤其當多接一人造成L下降，仍需由throughput等其他objective共同決定是否值得服務，
不能把L當成throughput達標的保證。超載較多而分數歸零後，此項也不再區分更嚴重超載。

第四項權重仍是0.15，逐步reward仍用 `0.15*(L_after-L_before)`；
例如從一台AP連3人變成不超載，參數1時此項reward為0.15×0.2=0.03。
訓練、固定驗證、最佳模型選擇、單次預測、批次對照及圖表均沿用同一算法與保存參數。
版本為 `placement_sinr_loss_load_penalty_v2`。新快照會保存參數；舊快照若缺少此參數，
仍使用原 `sum(min(n_i,cap))/U`，不繼承目前config的強度，也不改寫歷史數據。
既有best模型不重新評選；新分數的訓練效果需重新訓練比較。

# 2026-11-19：第五個 objective 與 AP 特徵

完整公式、35維欄位、所有AP配對距離編碼、相容性與三組消融設定見 [SINR_MARGIN.md](SINR_MARGIN.md)。
`SINR_MARGIN_REWARD_WEIGHT=0.10`、`SINR_MARGIN_TARGET_DB=3`、`SINR_MARGIN_DEFICIT_SCALE_DB=40`、
`SINR_MARGIN_AT_TARGET_SCORE=0.8` 均在 config.py；新增 reward 為加權的 Q 增量。
訓練/rollout/mini-batch/validation 的 JSON、CSV、NPZ與圖表同步記錄Q，best模型按五項最終評分。
