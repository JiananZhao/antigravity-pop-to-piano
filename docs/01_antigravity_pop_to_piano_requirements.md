# Antigravity Pop-to-Piano 專案需求規格書（PRD）

**專案名稱**：`JiananZhao/antigravity-pop-to-piano`  
**文件版本**：v1.2（納入環境 Spike、特徵快取契約、覆蓋率嚴謹定義、授權完整表與 NFR 補齊）  
**日期**：2026-12-06  
**單一權威來源**：本文件（`docs/01_antigravity_pop_to_piano_requirements.md`，v1.2）與配套架構文件（`docs/02_antigravity_pop_to_piano_architecture.md`，v1.2）作為開倉建置與本地同步之唯一基準。

## 1. 專案願景與核心定位

本專案旨在打造一套**模組化、零曲目硬編碼、演奏級品質**的開源「流行音樂轉鋼琴獨奏改編系統」。使用者輸入流行歌曲／通俗音樂音檔（包含人聲、鼓組、貝斯與伴奏樂器）後，系統透過「預訓練 MIR 模型提取 → 派生特徵快取 → 統一符號中間表示（IR）→ 內建硬約束之多風格編曲引擎 → 高保真渲染與 CI 審計」管線，輸出：

1. **演奏級雙軌 MIDI（`.mid`）**：明確區分右手（RH）與左手（LH），內含精準速度圖、三層聲部力度、可配置和聲驅動延音踏板（`CC64`），以及裝飾音／滾奏標記（`ornament` / `roll`）。
2. **高保真母帶級音檔（`320 kbps .mp3` / `.wav`）**：透過 `sfizz_render` 搭配 Salamander Grand Piano V3、自然音樂廳混響與 `-14 LUFS` 母帶處理渲染。
3. **量化品質審計報告（`audit_report.json`）**：自動輸出所有硬指標、主旋律／器樂覆蓋率與音高準確率，以及本次成果的權重授權等級（`provenance`），並直接串接 `pytest` CI 門禁。
4. **進階與長期目標**：
   - **一曲多風格改編**：同一份 `manifest.json` 可透過 `--style-only` 數秒切換 `ballad`、`pop_virtuoso`、`jazz_lounge`、`classical_nocturne`。
   - **可選五線譜輸出（Phase 3）**：在 MIDI 結構穩定後提供簡潔雙手五線譜（MusicXML / PDF）。

## 2. 授權政策與第三方權重邊界（重要聲明）

1. **倉庫原始碼 100% MIT License**：本專案所有自研程式碼、設定檔、測試與文件皆採 MIT 授權；**倉庫絕不打包、亦不再分發任何第三方模型權重**，所有權重均於執行時由使用者依各上游條款自行下載。
2. **預設權重成果使用範圍**：使用預設開源預訓練權重（含音源分離與人聲轉錄權重）所生成的成果，**僅限學術研究與個人非商業用途**；每次執行之 `manifest.json` 與 `audit_report.json` 皆會透過 `provenance` 欄位自動標註本次所使用權重的最高限制授權等級。
3. **開放問題（Open Problem — 可商用分離方案）**：目前開源社群公開的高品質音源分離權重（含 Demucs 與社群 RoFormer 系列）多訓練於 MUSDB18、MoisesDB 等非商用資料集，現階段**不存在一條端到端可商用的公開權重路線**。本專案不宣稱已具備商用模式，而是將「可商用音源分離方案（自訓練合規資料集或採用具明確商用授權之分離權重）」列為長期開放問題，並以可插拔後端架構保留替換能力。

### 2.1 第三方元件與預訓練權重授權實查分級表

| 元件／工具 | 程式碼授權 | 預訓練權重／二進位／資料授權（已核實） | 本專案定位與使用邊界 |
| --- | --- | --- | --- |
| **Demucs (`htdemucs` / `htdemucs_ft`)** | [MIT](https://github.com/facebookresearch/demucs/blob/main/LICENSE) | [僅供學術研究（Issue #327）](https://github.com/facebookresearch/demucs/issues/327)（作者明示權重不受 MIT 覆蓋，含 MUSDB18） | Stage 1 預設分軌主力（僅限研究／個人用）；執行時自行下載。 |
| **BS-RoFormer（可選）** | MIT（推論程式碼） | 社群公開權重大多僅限非商用／研究用途（多訓練於 MUSDB18 / MoisesDB） | Phase 2 `--hq-stems` 可選高精度人聲分離開關（僅限研究／個人用）。 |
| **beat_this** | [MIT](https://github.com/CPJKU/beat_this/blob/main/LICENSE) | [MIT（附訓練音檔版權提醒）](https://github.com/CPJKU/beat_this)（部分訓練音檔具版權，須使用者自行評估） | Stage 1 預設拍點／下拍追蹤器。 |
| **SOME（人聲轉 MIDI）** | [MIT](https://github.com/openvpi/some) | **[CC BY-NC-SA 4.0](https://github.com/openvpi/SOME/releases)**（Release 明示 `The model files apply CC BY-NC-SA 4.0 license`） | Stage 2 人聲主力插件（研究／個人用）；可插拔，可切 Basic Pitch 兜底。 |
| **Basic Pitch（ONNX）** | [Apache-2.0](https://github.com/spotify/basic-pitch/blob/main/LICENSE) | Apache-2.0（直接以 `onnxruntime` 載入其內附 ONNX 模型，避開 TF 與 Python 3.11 上限） | Stage 2 無人聲 `Other` 軌器樂主線預設引擎，兼任人聲轉錄兜底。 |
| **BTC-ISMIR19** | [MIT](https://github.com/jayg996/BTC-ISMIR19) | 原倉庫自帶 checkpoint（MIT；**附訓練音檔版權提醒**：使用 Isophonics / UsPop2002 / Robbie Williams 標註集，須自行評估用途） | Stage 2 和弦進行辨識主力（輸出完整機率分佈供三路投票）。 |
| **Salamander Grand Piano V3** | — | CC-BY 3.0 | Stage 4 預設鋼琴取樣音源（須保留署名）。 |
| **sfizz / `sfizz_render`** | BSD-2-Clause | BSD-2-Clause | Stage 4 SFZ 音源渲染器（Drive 快取二進位檔）。 |
| **ffmpeg** | LGPL v2.1+ / GPL（視編譯選項而定） | 系統預裝 CLI 工具（本倉庫不分發二進位檔） | Stage 1 轉碼與 Stage 4 混響／LUFS／320 kbps MP3 匯出。 |
| **POP909（Phase 2+ 可選）** | [MIT](https://github.com/music-x-lab/POP909-Dataset/blob/master/LICENSE) | 底層 909 首流行原曲受版權保護（僅限研究） | 僅供 Phase 2+ 可選小型符號伴奏模型實驗，不影響 Phase 1。 |

## 3. 目標輸入與適用範圍

- **支援範圍（In Scope）**：J-Pop、華語流行、歐美 Pop、抒情 Ballad、Pop-Rock、R&B、ACG 動漫歌曲（包含 `160–190 BPM` 高速燃曲），以及 AI 生成之流行歌曲。須完整覆蓋**有人聲段落**、**無人聲純器樂段落（前奏／間奏／Solo／尾奏）**，以及**尾段副歌轉調／升調（Modulation）**。
- **暫不處理範圍（Out of Scope）**：大型交響樂團總譜縮編、極端噪音金屬、無明顯調性與旋律線之實驗聲景；Phase 1 不包含完整五線譜製譜（留待 Phase 3）。

## 4. 現有專案複用與捨棄邊界（參考 `antigravity-piano-score-studio`）

- **直接複用／抽取共用**：`setup_assets.py`（`sfizz_render` Drive 快取與 Salamander V3 下載校驗）、`tempo_map.py` 與 `beat_this` 對齊邏輯、`stage4_render_calibrated.py` 渲染母帶後半段、`stage3_engrave_study_score.py` 的 `split_hands` Viterbi 與 `enforce_max_single_hand_chord_span`、`pedal_and_velocity.py` 的非頻譜純鋼琴演奏保護器（低音 `< MIDI 52` 力度上限、樂句呼吸弧線、琶音微張力、同音連擊抑制）。
- **嚴禁照搬**：`transcription_engines.py`（全混音純鋼琴轉錄）、`stage2_pitch_audit.py`（原曲頻譜幽靈音審計）、`pedal_and_velocity.py` 的逐音原曲頻譜閉環力度校準。

## 5. 前置實測基準線（實證痛點）

以《時間の縁側.mp3》（`394.56s`，G 大調，約 `75 BPM`）實測：
- **路線 B（`tsumugi-piano-cover-v2`）**：主觀約 **55–60 分**，硬傷為 **26.9%** `<80ms` 碎音、**94.9%** 踏板覆蓋且 **58.0%** 跨 ≥2 低音根音糊音、**33.1%** 機械柱式和弦砸鍵、主旋律與內聲部力度差僅 **+6.0**、**42 處**單手跨度 >16st（最大 28st），且 `67.55s` 發生 `75 → 150 BPM` 倍速跳變。
- **極簡路線 A 原型（`A_routeA_mvp_v1`）**：證實若不用專用人聲模型＋器樂轉錄，副歌會漏掉一半主旋律且最後 2 分鐘純器樂高潮出現 **18.6 秒**右手空白；若只用母帶總 RMS 分級，左手會卡死在單音低力度（最大跨度 `0` 半音）。

## 6. 功能需求明細（Functional Requirements）

### FR-1：音源分離、特徵快取與節拍結構（Stage 1）
- **FR-1.1 四軌分離**：預設使用 `htdemucs`（速度為 `_ft` 的 4 倍）；提供 `--hq-stems` 可選開關切換 `htdemucs_ft` 或 `BS-RoFormer`。
- **FR-1.2 拍點與先驗防倍速**：`beat_this` 結合全曲一致性 Viterbi；BPM 常見區間僅作為**軟先驗／懲罰項**（而非硬截斷），避免把 `160–190 BPM` ACG 動漫歌硬折半，同時防止曲中突發倍速跳變。
- **FR-1.3 派生特徵快取（`features_cache`）**：Stage 1 預先計算並快取 Bass CQT、Other Chroma、Drums 雙頻帶 Onset 包絡、4 軌 RMS、BTC 完整和弦機率分佈矩陣、`SOME` 與 `Basic Pitch (ONNX)` 原始音符事件；供 Stage 2 在無原始音檔下純 CPU 執行與本地 Fixture 迭代。

### FR-2：分段調性、雙線主旋律與三路投票和弦（Stage 2）
- **FR-2.1 分段調性偵測（`key_segments`）**：支援全曲轉調時間段（同時記錄 `key_root` 字串與 `key_root_pc` 整數 `0–11`），防止副歌升調被吸錯。
- **FR-2.2 雙線主旋律提取與清洗**：有人聲段採 `SOME`（可插拔至 `Basic Pitch ONNX`）；無人聲段對 `Other` 軌以 `Basic Pitch ONNX` 轉錄並經 Skyline＋連續性 Viterbi 抽出 Top-Line 器樂主線；輸出帶 `confidence` 與來源標記，清洗 `<80ms` 非裝飾性碎音並補齊 `<180ms` 連奏。
- **FR-2.3 完整流行和弦詞表與三路投票校正**：支援完整流行和弦詞表（`maj`, `min`, `maj7`, `min7`, `dom7`, `sus4`, `dim`, `aug`, `add9` 及斜線轉位 `G/B`、`D/F#`、`C/E`）。以 **BTC 完整機率分佈 ＋ Bass 軌低音根音 ＋ 主旋律強拍音** 三路一致性投票校正和弦並輸出 `confidence`；同步提取真實離散低音音符序列 `bass_notes` 供 Phase 2 級進低音線使用。
- **FR-2.4 段落強度與鼓組律動**：結合多軌 RMS、人聲活躍度與鼓組密度分位數劃分 `Tier 0–3`；依底鼓／軍鼓起音輸出每小節律動標籤（`sparse` / `steady` / `driving` / `syncopated`）。

### FR-3：約束式多風格鋼琴編曲引擎（Stage 3）
- **FR-3.1 統一 IR 契約與 `--style-only`**：Stage 3 嚴格只讀 `manifest.json`，支援數秒切換風格重編。
- **FR-3.2 Voicing DP 內建物理硬約束**：在聲部選音 DP 中直接內建硬約束——（1）單手跨度優先 `<=12`、硬上限 `<=16` 半音；（2）**雙手嚴格不交叉：左手最高音低於右手最低音（含右手內聲部三／六度與低八度疊音）至少 2 半音**；（3）雙手不同音、無重疊。`playability.py` 擔任最終斷言校驗器與極端兜底。
- **FR-3.3 三層力度階梯與可配置切分踏板**：主旋律 > 低音根音（`< MIDI 52` 設上限）> 內聲部伴奏；`CC64` 延音踏板由 IR 和弦／低音切換點生成，**抬腳時機（`pedal_release_offset_ms`，預設落鍵當下 `0 ms`）與重踩延遲（`pedal_press_delay_ms`，預設 `50–100 ms` 區間）皆設為可調設定參數**，經試聽實測鎖定。
- **FR-3.4 有意裝飾音標記**：華彩、倚音、快速經過音（可能 `<80ms`）與滾奏和弦（可能落入 `40ms` 判定窗）須標記 `ornament` / `roll`，審計時予以排除，避免誤殺。
- **FR-3.5 多風格擴充（Phase 3）**：以設定檔驅動 `ballad`、`pop_virtuoso`、`jazz_lounge`、`classical_nocturne`。

### FR-4：渲染、自動化審計與 CI 門禁（Stage 4）
- 靜默執行 `sfizz_render`（導向 `DEVNULL` 防 Colab 塞死）＋ Salamander V3 ＋ 音樂廳混響 ＋ `-14 LUFS` / `-1.0 dBTP` ＋ `320 kbps .mp3` 時長校驗；輸出 `audit_report.json`（含 `provenance` 授權等級）並對應 `pytest` CI 斷言。

## 7. 非功能需求與工程紀律（Non-Functional Requirements）

1. **硬體與效能預算**：在 Google Colab **T4 GPU（16 GB VRAM）**上穩定運行，全程不發生 OOM；快取就緒後單曲端到端（3–6 分鐘歌）控制在 **2–5 分鐘內**（另單獨計算首次冷啟動安裝依賴與下載權重／Salamander 音源之一次性耗時）。
2. **跨平台 CLI 支援**：核心管線支援 **Windows / macOS / Linux** 本機 CLI（CPU 執行 Stage 2–4，GPU 可選加速 Stage 1）。
3. **Colab 執行規範**：公開版 `notebooks/PopToPiano_Colab.ipynb` 採純 Python Cell（禁用 `%%bash`），**Notebook 本身不寫業務邏輯、僅呼叫 CLI**，支援 `sfizz_render` Drive 快取與 `AUTO_DISCONNECT_GPU = True` 自動斷開保護算力額度。
4. **Python 3.13 與無 TensorFlow 潔淨環境**：嚴格避開 TensorFlow 與舊版 `madmom` Cython 套件；`Basic Pitch` 強制經由 `onnxruntime` 執行，確保在 Colab Python 3.13 與現代 PyTorch 2.x 環境零衝突。
5. **倉庫純淨度與零硬編碼**：公開倉禁止出現個人路徑、個人 Runner 或受版權測試音檔；測試曲 Fixture 僅存派生特徵且置於 Drive／`.gitignore`；禁止針對單曲寫死參數。

## 8. 量化驗收標準與盲聽流程（Acceptance KPIs）

### 8.1 硬指標定義與門檻

| 審計指標 | 明確計算定義 | 路線 B 基準（實測） | Phase 1 門檻 | Phase 2–3 目標 |
| --- | --- | --- | --- | --- |
| **非裝飾性碎音率（`<80ms`）** | 排除 `ornament` 標籤後，`dur < 80ms` 音符數 ÷ 總音符數 | `26.9%` | **`< 3.0%`** | **`< 1.0%`** |
| **單手超 `16` 半音跨度數** | 排除 `roll` 滾奏後，單手 `<=40ms` 窗跨度 `>16st` 次數 | `42` 處（最大 28st） | **`0` 處** | **`0` 處** |
| **單手超 `12` 半音跨度率** | 排除 `roll` 滾奏後，單手 `<=40ms` 窗跨度 `>12st` 佔比 | `8.8%` | **`< 1.0%`** | **`0%`** |
| **跨根音糊踏板率** | 單次 `CC64` 踩踏內含 ≥2 不同低音音名之佔比 | `58.0%` | **`< 3.0%`** | **`< 1.5%`** |
| **主旋律與內聲部力度差** | 右手最高聲部平均力度 − 內聲部伴奏平均力度 | `+6.0` | **`>= +15.0`** | **`+18.0 ~ +26.0`** |
| **人聲主旋律覆蓋率（嚴謹版）** | **僅計右手最高聲部（Top-Voice）**有音符幀數 ÷ `Vocals` 活躍幀數 | **待 Step 0A 實測鎖定** | 實測基準鎖定（不低於路線 B） | 基準 `+5%` 以上 |
| **人聲主旋律音高準確率** | 右手最高聲部音高與**獨立參考音高追蹤器（非 `SOME`，如 `RMVPE`/`FCPE`）**在 `±0.5` 半音內一致之幀佔比 | **待 Step 0A 實測鎖定** | 實測基準鎖定 | `>= 85%` |
| **器樂主線覆蓋率（無人聲段）** | **僅計右手最高聲部**有音符幀數 ÷ 無人聲且 `Other` 活躍幀數（無 `>4s` 異常空白） | **待 Step 0A 實測鎖定** | 實測基準鎖定 | 穩定覆蓋前奏／間奏／尾奏 |
| **WAV / MP3 時長誤差** | `abs(mp3_dur - wav_dur)` | `< 0.1s` | **`< 0.15s`** | **`< 0.10s`** |

### 8.2 固定曲目集盲聽 A/B 驗收流程
1. **固定 3–5 首對照曲目集**（存個人 Drive，不進公開倉）：涵蓋（a）含大段純器樂高潮之慢板 J-Pop（《時間の縁側.mp3》）、（b）含尾段副歌升調之流行曲、（c）`160–190 BPM` 高速 ACG／Pop-Rock 曲。
2. **雙盲 A/B 評分**：與路線 B（`tsumugi-v2`）同採 Salamander + `-14 LUFS` 渲染並隨機匿名化，從五維度（旋律準確度、和聲乾淨度、段落張力與連貫性、器樂間奏完整度、整體耐聽度，各 20 分）評分。
3. **Phase 1 過關條件**：全部硬指標通過 `pytest` CI 門禁，且盲聽平均分 `>= 75` 分（和聲乾淨度、連貫性與整體耐聽度三項顯著優於路線 B）。

## 9. 三階段開發里程碑

- **Phase 1（Step 0 環境 Spike ＋ 雙 Schema 契約 ＋ 雙線主旋律 MVP）**：先於 Colab Python 3.13 跑通全部依賴環境 Spike 並量測路線 B 覆蓋率／準確率基準；鎖定 `features_cache` 與 `manifest.py`（v1.2）雙 Schema；建立 3–5 首測試曲特徵 Fixture；完成 Stage 1–4 與 `ballad` 風格編曲器，通過硬指標門禁與盲聽驗收。
- **Phase 2（音樂性質變：80 → 88 分）**：實作空拍華彩填花、基於 `bass_notes` 的級進低音線與聲部導引、再和聲與 Rubato；視規則織體自然度決定是否於 Phase 2+ 評估小型符號伴奏模型（研究用途）。
- **Phase 3（多風格引擎＋可選五線譜）**：擴充 `pop_virtuoso`、`jazz_lounge`、`classical_nocturne` 設定與模板，並視需求接入簡潔雙手五線譜匯出。
