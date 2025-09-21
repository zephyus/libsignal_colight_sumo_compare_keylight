# CoLight + SUMO（MoST/Monaco）完整環境變數與操作指南

更新日期：2025-09-22

本文件彙整在 Monaco/MoST 路網上使用 CoLight + SUMO 的所有關鍵參數、檔案位置、執行方式與常見排錯，確保實驗可復現、可比對、可審核。


原始專案 (MA2C-NC) 宏觀流程解析
根據 JSON 報告，原始實驗的流程如下：

一次性訓練：啟動一個總長度為 1,000,000 (一百萬) simulation steps 的訓練任務。

中途不評估：主訓練腳本本身不會在訓練過程中進行週期性的 test 或 evaluation。

最終存檔：訓練結束時，將最終的模型權重 (checkpoint-1000000.pt) 儲存下來。

獨立評估：使用一個獨立的 test.py 腳本，載入儲存好的模型權重，在一個完整的 episode (3600 steps) 中進行最終性能評估。

註：報告中提到的 online_tester 每 10 萬步評估一次，這應為一個可選的監控模組，而非主流程。為了產生可供論文繪製學習曲線的數據，我們將採納這個「每 10 萬步」的頻率作為我們的模型存檔點。

## 概覽



## 實驗對齊（Phase 1）：環境與交通流 Alignment（與 MA2C_NC「config_ma2c_nc_net_ten_times.ini」對齊）

已完成的對齊檢核與證據：

- 路網檔案（.net.xml）
  - 原始專案（real_net）與本專案（LibSignal）採用完全同一份 `most.net.xml`
  - SHA-256：`f6cac3323549267944b31be1d78e0f10b0f09dc7`（兩側一致）
  - 位置比對：
    - 原始：`my_deeprl_network_ori_test/envs/real_net_data/in/most.net.xml`
    - 本專案：`DaRL/LibSignal/data/raw_data/most/in/most.net.xml`

- 交通流檔（.rou.xml）
  - MA2C_NC 設定 `flow_rate = 325`、`seed = 12`；其生成的 `most_*.rou.xml` 與本專案現有的 `most_200.rou.xml` 內容一致。
  - 逐字比對與雜湊證據：`SHA-256 = c4f0d59816efdc3234dd2e28310d77f9d19b2fcb645dac6b9dbc382649250bdb`（生成器輸出與檔案一致）
  - 本專案的 `most.sumocfg` 預設指向 `in/most_200.rou.xml`，可用 `--route_tag <int>` 換用其他檔名（例如 `most_240.rou.xml`）。
  - 注意：目前資料夾中 `most_200.rou.xml` 與 `most_240.rou.xml` 內容相同（同一雜湊），僅檔名不同；若需不同流量版本，請使用 `scripts/gen_most_routes.py` 重新產生，並以不同 `--seed`（或調整腳本將 tag 納入隨機源）生成差異化流量。

- SUMO 模擬時間窗與步長
  - 時間窗（sumocfg）：`begin=0, end=3600`（兩側一致，1 小時 episode）
    - 本專案 `data/raw_data/most/most.sumocfg`、原始專案 `most_200.sumocfg` 皆顯示相同時間窗。
  - SUMO step-length：1 秒（`world/world_sumo.py` 中 `step_length = 1`）

- 控制時間尺度（MDP 對齊）
  - 動作間隔（action_interval / control_interval_sec）：5 秒
    - 原始：`control_interval_sec = 5`
    - 本專案：`configs/tsc/colight_most.yml` 的 `trainer.action_interval: 5`
  - 黃燈時間（yellow）：2 秒
    - 原始：`yellow_interval_sec = 2`
    - 本專案：`trainer.yellow_length: 2`
  - episode 長度：3600 秒（`steps=3600` 與 sumocfg `end=3600` 一致）

快速自我驗證（可選）：

```bash
# 驗證 net.xml 雜湊（兩側應相同）
sha256sum DaRL/LibSignal/data/raw_data/most/in/most.net.xml | awk '{print $1}'
sha256sum my_deeprl_network_ori_test/envs/real_net_data/in/most.net.xml | awk '{print $1}'

# 驗證 rou.xml 與生成器一致（325, seed=12）
python - << 'PY'
import importlib.util, hashlib
p='my_deeprl_network_ori_test/envs/real_net_data/build_file.py'
spec=importlib.util.spec_from_file_location('build_file', p)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
gen=mod.output_flows(325, seed=12)
file=open('DaRL/LibSignal/data/raw_data/most/in/most_200.rou.xml').read()
print('gen_sha', hashlib.sha256(gen.encode()).hexdigest())
print('file_sha', hashlib.sha256(file.encode()).hexdigest())
print('equal?', gen.strip()==file.strip())
PY
```

「ten_times」備註：
- 原始專案的 `config_ma2c_nc_net_ten_times.ini` 命名多用於標記「重複實驗/多次跑法」而非指定特殊路徑；其流量由 `flow_rate=325` 與 `seed` 在每回合生成。
- 本專案預設採用固定的 `most_200.rou.xml`；若需「每回合不同流量」或「多個既定流量版本」的公平對比，可：
  1) 使用 `scripts/gen_most_routes.py` 以不同 `--seed` 生成 `most_<tag>.rou.xml` 多版本；
  2) 透過 `--route_tag <tag>` 選取其一進行訓練或評估；
  3) 需要「每集更換 route」的流程可擴充 runner（目前 CLI 為單一 tag，若要逐 episode 輪替建議新增一個 manifest 機制）。

至此，Phase 1（三大關鍵：路網、流量、時間尺度）已與原始 MA2C_NC 實驗嚴格對齊，可進入下一階段（演算法與回饋定義對齊）。

## 關鍵檔案總覽

- SUMO 場景設定：`configs/sim/sumo_most.cfg`
---

## SUMO 場景設定（`configs/sim/sumo_most.cfg`）

- network: `sumo_most`
- dir: `data/`
- combined_file: `raw_data/most/most.sumocfg`（以 `-c` 啟動 SUMO）
- roadnetFile: `raw_data/most/in/most.net.xml`
- flowFile: `raw_data/most/in/most_200.rou.xml`
  - 可由 CLI `--route_tag <int>` 動態替換為 `most_<tag>.rou.xml`
- interval: `1.0`
- seed: `0`（SUMO 內部種子目前未額外傳遞；全域種子由 `--seed` 控制 PyTorch/NumPy）
- no_warning: `true`
- gui: `false`
- name: `most_real_net`（SUMO 連線標籤）

實際啟動（邏輯，world 內組裝）：
- `sumo -c data/raw_data/most/most.sumocfg --no-warnings true`
- `libsumo` 啟動，`step_length=1`，`RIGHT=true`

SumoCfg（`most.sumocfg`）時間窗：
- begin: `0`
- end: `3600`（1 小時 episode）

---

## 訓練與代理設定（主要覆寫在 `configs/tsc/colight_most.yml`）

- episodes: `280`（公平設定；可被 CLI `--episodes_override` 覆寫）
- steps: `3600`（每 episode 步數；可被 CLI `--steps_override` 覆寫）
- action_interval: `5`（每 5 秒決策一次）
- yellow_length: `2`（黃燈時間）
- model.graphic: `true`（啟用路網圖，關閉作為 baseline：將 graphic 設為 `false`）
- 探索參數（可選）：`epsilon`、`epsilon_decay`、`epsilon_min`
- 獎勵目標（可選）：`objective: queue|delay|hybrid`、`queue_scale`、`hybrid_alpha`

繼承自 `configs/tsc/colight.yml` 與 `configs/tsc/base.yml` 的其餘 CoLight 模型維度、batch、optimizer 等設定亦一併生效。

---

## 圖（Graph）與索引對齊

- 來源：從 `roadnetFile`（SUMO net.xml）解析出所有有號誌的節點（TLS）與其連接邊（TLS→TLS）
- 產物：`node_id2idx`、`node_idx2id`、`edge_*`、`node_degrees`、`sparse_adj`、`node_list/edge_list`
- 對齊保證：
  - 已修正所有 generator 排序需賦值的 bug（避免圖節點序與世界路口序不一致）
  - `phase_lengths` 與 `actions` 於模型端以「圖順序」處理，並在回寫世界時重排回「世界順序」
  - 不規則路網：各節點依其合法相位長度截斷 argmax

建議（可選）：在 `run_meta.json` 中記錄圖健康摘要（節點/邊數、度分佈、對稱率、索引映射摘要）。

---

## 常用 CLI 參數（`run.py`）

- `-t/--task tsc`（固定）
- `-a/--agent colight_most`（或 `colight`/`colight_nograph`）
- `-w/--world sumo`
- `-n/--network sumo_most`
- `--interface libsumo|traci`（預設 `libsumo`）
- `--seed <int>`（設定全域隨機種子）
- `--episodes_override <int>`（覆寫 episodes）
- `--steps_override <int>`（覆寫 steps）
- `--route_tag <int>`（例如 200/240/280，動態切換 `most_<tag>.rou.xml`）
- `--prefix <run_name>`（輸出目錄命名前綴）
- `--ngpu <id|-1>`（-1 表 CPU）

---

## 執行範例

注意：請先在 shell 匯入 SUMO 環境變數

```bash
export SUMO_HOME=/usr/share/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
```

- 短測（無圖 baseline，2 集 × 1200 步，route_tag=200）

```bash
python run.py -t tsc -a colight_nograph -w sumo -n sumo_most \
  --interface libsumo --prefix smoke_nograph_tag200_e2_s1200 \
  --seed 12 --ngpu -1 --episodes_override 2 --steps_override 1200 \
  --route_tag 200
```

- 短測（啟用圖，20 集 × 1200 步，route_tag=200）

```bash
python run.py -t tsc -a colight -w sumo -n sumo_most \
  --interface libsumo --prefix colight_most_20e_s1200_tag200 \
  --seed 12 --ngpu -1 --episodes_override 20 --steps_override 1200 \
  --route_tag 200
```

- 正式公平設定（啟用圖，episodes≈280、steps=3600）

```bash
python run.py -t tsc -a colight_most -w sumo -n sumo_most \
  --interface libsumo --prefix colight_most_1m_tag200 \
  --seed 12 --ngpu -1 --route_tag 200
```

---

## 輸出與追蹤

- 輸出根目錄：`data/output_data/`
- 主要子目錄：
  - `logger/`：訓練過程指標（BRF）
  - `model/`：模型檔（若 `save_model: true`）
  - `replay/`：回放/資料集（若啟用）
  - `meta/run_meta.json`：
    - git commit、seed、network/world/agent
    - `net/route/sumocfg` 絕對路徑與 SHA256
    - `route_tag` 與 preflight 檢查報告

備註（Checkpoint 存檔語義）：
- 為了對齊「每 ~10 萬步」的監控間隔且避免在 e=0 立即存檔，訓練器已調整為在完成某個 episode 之後，當 `(e+1) % save_rate == 0` 時才觸發存檔，且檔名使用 `e+1`（以人類直觀的第 N 集編號命名）。
- 例如在 MoST（steps=3600）下，設定 `logger.save_rate: 28` 時，將會在完成第 28、56、84、... 集後分別產生 `28_*.pt`、`56_*.pt`、`84_*.pt` 等檔案，對應於每次約 100,800 步的間隔（避免了初次 3,600 步的早存檔）。

---

## 常見問題排除（Troubleshooting）

- 指標全為 0（queue/delay/reward/throughput/travel time = 0）
  1) 檢查 `data/raw_data/most/in/most_<tag>.rou.xml` 是否存在且 tag 正確
  2) 可獨立測：`sumo -c data/raw_data/most/most.sumocfg`（或 `sumo-gui`）是否能看到車輛產生
- 路口/相位錯位或 out-of-range
  - 確認使用最新修正（generator 排序賦值、相位長度按圖順序對齊、回寫世界時重排）
- GUI 需求
  - 將 `configs/sim/sumo_most.cfg` 內 `gui` 設為 `true`，或以 `sumo-gui` 手動啟動驗證路徑
- SUMO 未載入 tools
  - 確認環境變數：`SUMO_HOME` 與 `PYTHONPATH`（包含 `$SUMO_HOME/tools`）

---

## 版本與再現性建議

- 固定 `--seed` 以控制 PyTorch/NumPy 隨機性
- 若需控制 SUMO 內部隨機性，可擴充在 `world/world_sumo.py` 中傳入 `--seed` 至 SUMO 命令
- 建議保留 `meta/run_meta.json` 與 `file_hashes.json` 於實驗彙報
- 可選：在 meta 中加入圖健康摘要（節點/邊、度分佈、對稱率、索引映射摘要）

---

## 參考與原始碼位置

- `configs/sim/sumo_most.cfg`
- `configs/agents/tsc/colight_most.yml`
- `configs/tsc/colight_most.yml`, `configs/tsc/colight.yml`, `configs/tsc/base.yml`
- `world/world_sumo.py`
- `common/utils.py`（SUMO 圖解析）
- `run.py`（CLI、preflight、meta）

如需我把「圖健康摘要」自動寫入 `run_meta.json`，告訴我要啟用的欄位（節點數、邊數、degree min/avg/max、對稱率、索引映射 checksum 等），我可以幫你補上最小風險的紀錄程式碼。
