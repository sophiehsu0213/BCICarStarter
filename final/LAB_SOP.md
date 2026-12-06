# 實驗室 SOP（SSVEP BCI 車）— 可印一頁

指令都在 `C:\BCI\BCICarStarter` 執行，`py` = `.venv\Scripts\python.exe`。

## 出門前（筆電）
- [ ] `final\run_mock.bat` 能開、fps 接近 60；插電、電源模式「最佳效能」
- [ ] 車已藍牙配對（HC-05/06，PIN 1234/0000）；`py manual_test.py --list-ports` 看得到 COM
- [ ] 帶：筆電＋充電器、車＋充飽電池、導電膠、棉花棒、延長線、隨身碟（備份資料）

## 到實驗室架設（約 10 分鐘）
1. 車開電源 → 放在賽道起點。
2. Cygnus 開機 → 開 LSL 串流（記下 stream 名稱）；若 EEG 由別台電腦送，筆電需在同一網路、防火牆允許 python。
3. 戴帽：**O1、O2、Pz** 優先補膠到阻抗穩定；參考／接地電極要確實接觸。
4. 操作人坐在螢幕正前方約 60 cm，螢幕亮度調高、關掉附近閃爍光源。

## 執行 `lab_day`（每位操作人約 15 分鐘）
```
py -m final.lab_day --subject <名字>              # 從頭：檢查 → 錄製 → 校正 → 試車
py -m final.lab_day --subject <名字> --from calibrate   # 已錄好，只重算
py -m final.lab_day --subject <名字> --freqs 8,12,15    # 換頻率重錄
```
每步前：**Enter** 執行、**s** 跳過、**q** 離開（之後用 `--from <check|record|calibrate|drive>` 接著做）。

| 步驟 | 時間 | 看什麼 |
|---|---|---|
| 1 通道檢查 | 1 分 | O1/O2/Pz 都要「好」；實測取樣率接近標稱 |
| 2 錄製 | 約 4.5 分 | 按 SPACE 開始；看紅框，休息時才眨眼 |
| 3 校正 | 1 分 | 摘要出現「[OK] 達標」；否則照建議換頻率或重錄 |
| 4 試車 | 5 分 | 先模擬車（Enter），再真車（r）；SPACE 啟動、ESC 結束 |

## 常見問題
| 狀況 | 處理 |
|---|---|
| 找不到 stream | Cygnus 有沒有按開始串流？同網路？防火牆？`py manual_test.py --list-streams`；有多個時加 `--stream Cygnus` |
| 通道「壞」 | 補膠、壓緊、檢查參考電極；Fp2/T7/T8 壞不影響（沒用到） |
| 誤觸多／方向判錯 | 換頻率重錄：`--freqs 8,12,15` 或 `--freqs 12,15,20`；避開 10 Hz（alpha） |
| 最弱方向步數不足 | 校正摘要若提示某頻率最穩，把它換給前進（forward 用最多） |
| 車不動 | 畫面要顯示 ARMED；藍牙 COM 錯 → `--port COM?`（`--list-ports` 查）；車子電池 |
| 畫面卡、fps 低 | 插電、關其他程式；不要用遠端桌面/SSH 跑刺激畫面 |

## 備案：混合式（咬牙＋眨眼，約 5 分鐘）
SSVEP 不穩時用。屬 Hybrid（等級低一級；純 artifact 是否合格先問助教）。
```
py -m final.lab_day --subject <名字> --mode hybrid                 # 檢查 → 錄製＋校正（約 2 分）→ 試車
py -m final.lab_day --subject <名字> --mode hybrid --turns ssvep   # 模式 B：咬牙前進、SSVEP 轉彎（含 EEG；需先做過 SSVEP 校正）
py -m final.hybrid_car --profile <名字> --port COM?                # 直接開車
```
- 對應（profile 的 `hybrid.actions` 可改）：**咬牙一下＝前進一步**、**眨兩下＝左**、**眨三下＝右**；自然單眨不動作。
- 錄製提示：放鬆 20 秒 → 嗶聲時咬牙 ×5 → 眨兩下 ×5 → 眨三下 ×5 → 自然眨眼 30 秒。
- 需要：**Fp1** 接觸良好（眨眼），以及至少 2 個好通道（咬牙；Fp2/T7/T8 沒接也可以）。
- 摘要出現「未達標」→ 咬牙用力一點、眨眼明確、連眨別太慢（間隔 < 0.6 秒），再錄一次。
- 眨眼指令在最後一眨後約 0.8 秒才送出（要等確定沒有下一眨）；咬牙約 0.35 秒就送出。

## 比賽當天
1. 提早到、照「架設」做完 → `lab_day --from check` 確認通道。
2. 用**當天**資料：`lab_day --subject <名字>` 重錄＋校正（帽子重戴後舊設定不一定準）；備案也重做 `--mode hybrid`。
3. 上場：`py -m final.ssvep_car --profile <名字> --port COM?` → 起點按 SPACE。
4. 有狀況先按 **SPACE（停）**，必要時 ESC。
5. 結束後備份 `final\recordings\`、`final\logs\`、`final\profiles\`。
