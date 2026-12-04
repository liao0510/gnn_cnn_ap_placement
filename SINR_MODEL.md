# AP-client／AP-AP 獨立加權 SINR 模型

環境版本：`ap_mesh_access_weighted_sinr_ofdma_v3`。各網路結構與輸入維度不變，
但鏈路與特徵數值的環境意義改變，新環境需要重新訓練。

`config_radio.py` 集中設定 `ACCESS_INTERFERENCE_WEIGHT = 0.1667` 與
`MESH_INTERFERENCE_WEIGHT = 0.1667`。係數須為 [0,1] 有限數值；0=SNR，1=完整干擾。
這是有效干擾近似，不等同實際配置六個頻道，也不實作封包活動率或頻道排程。

## 兩種鏈路的用途

- **AP-AP**：用雙向加權 SINR 建立所有達標邊，允許環狀拓樸。
  `MESH_SNR_THRESHOLD_DB` 保留舊設定名稱，但在 Mesh weight>0 時是 SINR 門檻。
  第一顆 AP 自成 Mesh；硬限制下每次放置後必須全部連通。
- **AP-client**：依每個候選服務 AP 的 SINR 選擇單一 AP，且必須在服務 Mesh 中、
  SINR 不低於 `CLIENT_SINR_THRESHOLD_DB = 4.0`。沒有合法候選者時不關聯，throughput=0。
- 不模擬 AP-AP 資料轉送、backhaul 容量或其資源開銷。
- radio 預設門檻仍為 13 dB，現有訓練腳本明確覆寫為 4 dB。
  對三顆以上雙向連通 Mesh，必要條件為 weight < 10**(-threshold/10)。
  因此 0.1667 配 4 dB 可研究，配 13 dB 無解；程式會明確報錯，不放寬限制。

## 干擾假設與計算

`ACCESS_INTERFERENCE_MODEL = 'weighted_full_band_all_aps_always_on'`：所有已部署 AP
在相同參考頻寬持續同時同頻發射，包括沒有關聯 clients、以及不在服務 Mesh 的 AP。
干擾活動不隨被評估 clients 的 demand 是否達標而停止，屬固定背景滿載干擾近似。
不是逐包 Wi-Fi MAC、CSMA/CA、碰撞或重傳模擬。

對 client u、候選服務 AP i：

`SINR_ui = P_iu / (N_u + access_weight * sum(P_ju for every deployed AP j != i))`

對 AP i→AP j：

`SINR_ij = P_ij / (N_j + mesh_weight * sum(P_kj for k not in {i,j}))`

雙向分開計算，不包含接收 AP 自己的發射。期望訊號與雜訊不乘干擾係數。
加權 Mesh／Access 都使用未截斷的物理 RSSI 轉線性功率；不能套用神經網路／
顯示用的 −100 dBm 下限，否則會把遠處或牆後 AP 的干擾人為抬高。
僅 Mesh weight=0 保留歷史參考 SNR 路徑的 [−100,−20] 截斷以相容舊模型。
報表 `interference_mw` 是有效加權干擾，`raw_interference_mw` 是原始總和。
Mesh 邊以 `sinr_a_to_b_db / sinr_b_to_a_db / sinr_db` 表示實際判斷值；
保留 `snr_*` 作無干擾參考及歷史相容，不能把這些欄位誤當加權 SINR。

- 所有接收功率都在 **client 位置**取值；不是量在服務 AP 位置。
- dBm 先用 `10**(dBm/10)` 轉 mW，再加總；不取 AP 數量平均。
- 服務 AP 不作為自己的干擾；其他 AP 的干擾不由 Mesh 邊決定。
- 用每個候選者的其他功率直接加總，避免總功率減去強訊號的浮點消去誤差。
- 不同 client 各自具有不同接收功率與干擾。
- 全部同頻、固定功率、持續發射時，最高 SINR 與最高 RSSI 的排序相同，但關聯門檻、
  MCS 和 throughput 可能與舊 SNR 模型相差很大。

每新增一顆 AP，訓練、驗證、單次 predict、batch 的共用環境函式都會重新計算
**所有 clients 的所有候選 SINR、關聯、各 AP 的 RU 與 throughput**。
既有 AP 的傳播地圖可重用，不需要重新做相同射線計算。

Mesh 合法位置遮罩也重算加入候選 AP 後的全部 AP 邊與全圖連通性。
利用既有 forward/reverse 傳播地圖按 1024 格分塊向量化檢查，不逐格呼叫
Channel Model；舊邊可消失，只要新圖仍全部連通即可。無合法位置就報錯。

逐對干擾占比、移除單一干擾 AP 的 SINR 損失、餘裕與 MCS 使用同一份權重。
所有模型、驗證、單次／批次預測、random baseline 共用此環境。
舊 v2 快照未存權重時，Access=1、Mesh=0；顯式選取舊模型會重播其原環境。
自動最新模型只選目前環境版本與相同干擾權重，避免混用新舊結果。

## MCS / RU / throughput

維持現有 MCS threshold 表作為等效 SINR 接收性能近似，不宣稱是 IEEE 規範 PER 曲線。
MCS 由 SINR 決定，PHY rate 仍用 RU 資料子載波數 × 每符號位元數 × 編碼率 ×
空間串流數 / OFDM 符號時間計算；MAC efficiency、等大小 RU、超額 client 的輪流服務、
以及 `T = min(demand, scheduled_capacity)` 的公式不變。不能再額外除一次 client 數量。

本模型採平坦頻率響應、固定 PSD、全頻帶干擾近似，RU 分配後不依頻率位置重算 SINR；
未使用 RU 不產生干擾空白的收益，也不重新集中功率。RU 仍透過資料子載波數改變速率。

## 接收功率、coverage 與模型狀態

- 傳播函式保留低於 -100 dBm 的實際接收功率，避免把極弱訊號抬高成虛假干擾。
  距離、牆體損耗與射線演算法不變；AP-AP 環境入口保留舊 RSSI 範圍以保持 Mesh SNR 判斷。
- Coverage 仍是服務 Mesh 的 RSSI >= -60 dBm，在非牆體格點的比例。
  它是訊號覆蓋，不是 SINR 覆蓋。
- CNN 9 通道、節點 15 特徵與 attention 結構不變；client 節點第 5 欄改存
  正規化 SINR（-40～40 dB 映射至 0～1，範圍外裁切）。RSSI 仍使用原正規化。
- Reward 公式與權重、PPO 設定不變；throughput 增量會自然反映新增干擾造成的退步。

## 新報表欄位

- AP-client：`sinr_db`、`connected_AP_SINR`；舊 `snr_db` / `connected_AP_SNR`
  不再用於 client。
- 各候選 client link：RSSI、SINR、干擾 mW / dBm、雜訊 dBm、干擾加雜訊 dBm、
  干擾 AP 清單、Mesh 資格與是否達標。
- 各 client allocation / batch CSV：SINR、MCS、RU、throughput 與關聯鏈路的功率資料。
  未關聯時沒有服務鏈路，這些關聯功率欄位為 null；完整候選資訊仍在 `client_links`。
- 無其他干擾源時 `interference_mw=0`，其 dBm 欄位為 null，避免非標準 JSON 的負無限大。
- 圖上 AP-client 註記、右側欄、client 表格與 batch SINR ECDF 均使用 SINR。
  AP-AP 邊與 Mesh 表格仍標 SNR。

## 舊模型與結果

舊 SNR 模型與既有報表保留原檔。新環境不會自動載入舊模型，也不會將舊 client SNR
報表改標為 SINR。先執行新環境訓練後，再執行 predict / batch；新實驗會保存 SINR 設定快照。
原本 Gamma sweep 的比較屬於 SNR 環境，不能直接作為新環境的模型效果。
