# Antigravity Pop-to-Piano 系統架構與技術設計規格書

**目標倉庫**：`JiananZhao/antigravity-pop-to-piano`  
**架構路線**：升級版路線 A（預訓練 MIR 感知層＋特徵快取 → 統一符號 IR `manifest.json` → 內建可彈性約束之多風格編曲引擎 → 高保真渲染與 CI 審計）  
**版本**：v1.2（納入 Python 3.13 ONNX Spike、Stage 1 特徵快取 Schema、右手最低音防交叉、BPM 軟先驗、可調踏板與 `provenance`）  
**日期**：2026-12-06

## 1. 系統總體架構與核心設計哲學

本系統將流行歌轉鋼琴獨奏嚴格解耦為**四個獨立層級**，並以**兩份強型別契約**貫穿全流程：
1. **`features_cache`（Stage 1 → Stage 2 契約）**：由 GPU 感知層一次性產出的純派生特徵（無原始受版權音訊），包含低音 CQT、和聲 Chroma、鼓組分頻 Onset、4 軌 RMS、**BTC 完整和弦機率分佈矩陣**以及 `SOME`／`Basic Pitch (ONNX)` 原始音符事件。這使得 **Stage 2 徹底脫離原始音檔，成為 100% 純 CPU 的高速確定性模組**。
2. **`manifest.json`（Stage 2 → Stage 3 契約，Pydantic v2 + JSON Schema）**：涵蓋分段轉調 `key_segments`、真實低音序列 `bass_notes`、帶信心度之雙線主旋律與三路投票和弦、段落能量與鼓組律動，以及權重溯源 `provenance`。Stage 3–4 只讀 `manifest.json`，原生實現 `--style-only` 秒級風格切換。

### 1.1 端到端資料流管線

```mermaid
flowchart LR
    A["輸入音檔 (MP3/WAV/FLAC)"] --> B["Stage 1 感知層 (GPU 跑一次)<br/>htdemucs + beat_this + SOME/BasicPitch(ONNX)/BTC"]
    B --> C["派生特徵快取 (不含音訊)<br/>features_cache.npz + features_meta.json"]
    C --> D["Stage 2 理解層 (純 CPU)<br/>分段轉調 + 雙線旋律融合 + 三路投票和弦"]
    D --> E["統一符號 IR (Pydantic 驗證)<br/>manifest.json (含 provenance)"]
    E --> F["Stage 3A 規劃與 Voicing DP<br/>風格 YAML + 內建跨度/不交叉硬約束"]
    F --> G["Stage 3B 校驗與表情層<br/>playability 斷言 + 三層力度 + 可調切分 CC64"]
    G --> H["演奏級雙軌 MIDI (RH/LH + ornament/roll 標記)"]
    H --> I["Stage 4 渲染與 CI 審計<br/>sfizz_render + Salamander + LUFS + pytest"]
    I --> J["320 kbps MP3 + audit_report.json"]
```

## 2. 倉庫目錄結構與模組職責

```text
antigravity-pop-to-piano/
├── LICENSE                             # 倉庫原始碼 100% MIT License（不打包、不分發任何權重）
├── README.md                           # 快速上手、授權分級表（明示預設權重限研究/個人用）、風格範例
├── docs/
│   ├── 01_antigravity_pop_to_piano_requirements.md   # v1.2 需求規格書（小寫檔名跨平台一致）
│   └── 02_antigravity_pop_to_piano_architecture.md   # v1.2 架構設計書（小寫檔名跨平台一致）
├── pop_to_piano.py                     # 統一 CLI 入口（支援 Win/macOS/Linux、--style、--style-only、--rerender-only）
├── requirements.txt                    # 純 PyTorch 2.x + onnxruntime + NumPy 2.x（無 TensorFlow / 舊 madmom）
├── config.example.json                 # 全局設定（含可調踏板時機、BPM 先驗參數、風格覆寫）
├── notebooks/
│   └── PopToPiano_Colab.ipynb          # 通用公開版 Colab T4 入口（純 Python Cell，僅呼叫 CLI，無業務邏輯）
├── scripts/
│   └── env_spike_colab.py              # Step 0A Colab Python 3.13 環境 Spike 驗證腳本
├── src/
│   ├── __init__.py
│   ├── features_schema.py              # Step 0 契約一：Stage 1 派生特徵快取 Schema（npz + meta JSON）
│   ├── manifest.py                     # Step 0 契約二：Pydantic v2 IR 模型（v1.2）、provenance 與 JSON Schema 匯出
│   ├── tempo_map.py                    # [複用] beat_this 拍點對齊、BPM 軟先驗與全曲一致性 Viterbi 防倍速
│   ├── stage1_perception/
│   │   ├── __init__.py
│   │   ├── separate.py                 # 預設 htdemucs（--hq-stems 切換 htdemucs_ft / BS-RoFormer），soundfile 讀寫
│   │   ├── raw_extractors.py           # GPU/ONNX 推論：beat_this、SOME（可插拔）、Basic Pitch (onnxruntime)、BTC（完整機率）
│   │   └── feature_extractor.py        # 預先計算 Bass CQT、Other Chroma、Drums 雙頻帶 Onset、4 軌 RMS 並寫入 features_cache
│   ├── stage2_understanding/
│   │   ├── __init__.py
│   │   ├── key_segmentation.py         # 分段調性偵測（key_segments，同時輸出 key_root 字串與 key_root_pc 整數）
│   │   ├── melody_fusion.py            # 人聲＋無人聲 Other（Basic Pitch Skyline+Viterbi）融合與 80/180ms 清洗
│   │   ├── chord_refiner.py            # 三路一致性投票（BTC 完整機率 + Bass 根音 + 主旋律強拍音）＋ bass_notes 提取
│   │   ├── drum_groove.py              # 讀取快取 Drums Onset 與分頻能量，輸出每小節律動標籤
│   │   └── section_energy.py           # 讀取快取 4 軌 RMS 與活躍度，輸出分位數 4 級強度（Tier 0–3）
│   ├── stage3_arrange/
│   │   ├── __init__.py
│   │   ├── base_style.py               # 風格 YAML 載入器與織體模板規劃（風格＝設定檔，不改引擎）
│   │   ├── styles/
│   │   │   ├── ballad.yaml             # Phase 1 預設：抒情獨奏（1-5-8-10 流動琶音）
│   │   │   ├── pop_virtuoso.yaml       # Phase 3：燃系流行／動漫華麗版（16 分推進、八度強奏）
│   │   │   ├── jazz_lounge.yaml        # Phase 3：爵士酒館（7/9/13 再和聲、Rootless Voicing、Swing）
│   │   │   └── classical_nocturne.yaml # Phase 3：古典夜曲（寬跨度三連音／六連音伴奏）
│   │   ├── voicing_dp.py               # 核心 DP 選音器：最小化聲部進行距離，內建 <=12/16st、LH_max < RH_min-2 硬約束
│   │   ├── fill_generator.py           # [Phase 2] 依 vocal_rests 生成華彩過門（自動打 ornament 標籤）與級進低音
│   │   ├── playability.py              # [抽取複用] 最終物理可彈性斷言校驗器（Validator）與極端邊界兜底
│   │   └── expression.py               # [抽取複用] 三層力度、低音保護(<52)、可配置切分 CC64 踏板、Rubato
│   ├── stage4_render/
│   │   ├── __init__.py
│   │   ├── setup_assets.py             # [複用] Salamander V3 + sfizz_render Drive 快取還原
│   │   └── render_master.py            # [複用] sfizz_render 靜默渲染 + 混響 + LUFS/Limiter + 320k MP3 校驗
│   └── audit.py                        # 全 KPI 審計（排除 ornament/roll、僅計 RH 最高聲部覆蓋率＋獨立音高準確率＋provenance）
└── tests/
    ├── test_schemas.py                 # features_cache 與 manifest.py (v1.2) 雙 Schema 驗證
    ├── test_voicing_dp_playability.py  # Voicing DP 硬約束（<=12/16st、LH_max <= RH_min-2、不同音）測試
    ├── test_chord_three_way_vote.py    # BTC 完整機率 + Bass + 主旋律三路投票與轉位測試
    ├── test_expression_pedal.py        # 可調切分踏板零跨根音、三層力度階梯與低音上限測試
    └── test_audit_gate.py              # audit_report.json 硬指標 CI 門禁（含 ornament/roll 排除邏輯）
```

## 3. 雙層契約 Schema（Step 0 優先鎖定）

### 3.1 契約一：Stage 1 派生特徵快取（`features_cache.npz` + `features_meta.json`）
不含任何原始音檔，使 Stage 2 可在本地 CPU 秒級重跑且不洩漏受版權音訊：
- **`features_cache.npz`（壓縮 NumPy 陣列）**：
  - `frame_times` (`float32[T]`)：統一特徵時間軸（例如 `hop=256 @ 22050Hz`）
  - `cqt_bass` (`float32[36, T]`)：`Bass` 軌 `C1–C4` 低頻 CQT 能量
  - `chroma_other` (`float32[12, T]`)：`Other` 軌諧波 CQT Chroma
  - `drums_onset_kick` (`float32[T]`) 與 `drums_onset_snare` (`float32[T]`)：`Drums` 軌雙頻帶起音包絡
  - `stem_rms` (`float32[4, T]`)：`vocals` / `bass` / `drums` / `other` 四軌逐幀 RMS
  - `btc_chord_probs` (`float32[T_c, C]`)：**BTC 完整和弦機率分佈矩陣**（供 Stage 2 三路投票，而非僅存 argmax）
  - `beat_activations` (`float32[T_b, 2]`)：`beat_this` 拍點與下拍原始激活曲線
- **`features_meta.json`**：記錄 `schema_version`、`audio_duration_sec`、BTC 詞表映射、原始 `some_raw_notes`、`basic_pitch_other_notes`、`independent_ref_f0`（獨立參考音高追蹤曲線，專供審計計算音高準確率，避免 `SOME` 自己考自己）以及 Stage 1 模型版本與授權 `provenance`。

### 3.2 契約二：統一樂理 IR（`manifest.json` Schema v1.2）

```json
{
  "schema_version": "1.2",
  "provenance": {
    "code_license": "MIT",
    "effective_output_license_tier": "research_and_personal_only",
    "backends": {
      "separator": {"name": "htdemucs", "weight_license": "research_only"},
      "beat_tracker": {"name": "beat_this", "weight_license": "mit_with_training_data_notice"},
      "vocal_melody": {"name": "SOME", "weight_license": "cc_by_nc_sa_4_0"},
      "instrument_lead": {"name": "basic-pitch-onnx", "weight_license": "permissive"},
      "chord_recognizer": {"name": "BTC-ISMIR19", "weight_license": "mit_with_training_data_notice"}
    }
  },
  "audio": {
    "source_id": "sample_track_01",
    "duration_sec": 394.56,
    "sample_rate": 44100
  },
  "tempo_map": {
    "primary_bpm": 74.9,
    "beats_sec": [0.35, 1.15, 1.95],
    "downbeats_sec": [0.35, 3.55, 6.75],
    "time_signatures": [
      {"start": 0.0, "end": 394.56, "numerator": 4, "denominator": 4}
    ]
  },
  "key_segments": [
    {"start": 0.0, "end": 285.0, "key_root": "G", "key_root_pc": 7, "key_mode": "major", "confidence": 0.92},
    {"start": 285.0, "end": 394.56, "key_root": "Ab", "key_root_pc": 8, "key_mode": "major", "confidence": 0.89}
  ],
  "bars": [
    {
      "bar_idx": 0,
      "start": 0.35,
      "end": 3.55,
      "energy_tier": 0,
      "vocal_active_ratio": 0.0,
      "other_active_ratio": 0.85,
      "drum_groove": "sparse"
    }
  ],
  "chords": [
    {
      "bar_idx": 0,
      "half_idx": 0,
      "start": 0.35,
      "end": 1.95,
      "symbol": "G/B",
      "root_pc": 7,
      "bass_pc": 11,
      "quality": "maj",
      "pitch_classes": [7, 11, 2],
      "confidence": 0.88
    }
  ],
  "bass_notes": [
    {"start": 0.35, "end": 1.15, "pitch": 43, "confidence": 0.90},
    {"start": 1.15, "end": 1.95, "pitch": 42, "confidence": 0.87}
  ],
  "melody_lead": [
    {
      "start": 12.10,
      "end": 12.65,
      "pitch": 71,
      "velocity_hint": 0.78,
      "confidence": 0.91,
      "source": "vocal",
      "phrase_id": 1
    }
  ],
  "vocal_rests": [
    {"start": 24.50, "end": 26.80, "duration_beats": 2.88, "next_target_pitch": 74}
  ]
}
```

## 4. 逐階段核心技術設計（v1.2 關鍵修訂）

### 4.1 Stage 1 感知層（GPU，單次執行＋寫入 `features_cache`）
- **音源分離**：預設 **`htdemucs`**（速度為 `_ft` 的 4 倍），`htdemucs_ft` 與 `BS-RoFormer` 列為 `--hq-stems` 可選開關；統一透過 Python API＋`soundfile` 寫檔避開 `torchaudio.save` 雷。
- **Basic Pitch Python 3.13 相容方案**：因 PyPI `basic-pitch 0.4.0` 僅支援至 Python 3.11 且於 ≥3.11 預設拉取 TensorFlow，本專案**不直接 `pip install basic-pitch`**，而是透過 **`onnxruntime`** 直接載入其 Apache-2.0 授權的 ONNX 模型執行 `Other` 軌器樂複音轉錄（零 TensorFlow、原生支援 Python 3.13）。
- **BTC 完整機率輸出**：直接載入原倉庫 [jayg996/BTC-ISMIR19](https://github.com/jayg996/BTC-ISMIR19) 自帶 checkpoint，在 Stage 1 保存未經 argmax 截斷的完整和弦機率分佈 `btc_chord_probs` 供 Stage 2 三路投票。
- **拍點與 BPM 軟先驗**：`beat_this` 輸出激活曲線後，於全曲一致性 Viterbi 中對「曲中半倍／倍速突變」施加高懲罰，對常見流行速域施加**溫和軟先驗**而非 `[58, 136]` 硬截斷，確保 `160–190 BPM` ACG 燃曲正確保持原速。

### 4.2 Stage 2 理解層（100% 純 CPU，僅讀 `features_cache`）
1. **分段調性（`key_segmentation.py`）**：滑動 8–16 小節窗對 `chroma_other`＋`cqt_bass` 執行 Krumhansl-Schmuckler＋高切換懲罰 Viterbi，產出含 `key_root` 與 `key_root_pc` 的 `key_segments`。
2. **雙線主旋律融合（`melody_fusion.py`）**：依小節 `vocal_active_ratio` 切換來源；無人聲段對 `basic_pitch_other_notes` 執行 Skyline＋連續性 Viterbi 抽出 Top-Line 器樂旋律；依對應 `key_segments` 做溫和調性吸附與 `<80ms` 非裝飾性碎音清洗／`<180ms` 連奏延伸。
3. **三路投票和弦校正與低音線（`chord_refiner.py`）**：融合 `btc_chord_probs`（完整機率）＋ `cqt_bass` 低音主頻 ＋ 右手主旋律強拍音進行三路一致性投票與 Viterbi 平滑，涵蓋完整流行詞表（`maj`/`min`/`maj7`/`min7`/`dom7`/`sus4`/`dim`/`aug`/`add9` 及轉位）；同時從 `cqt_bass` 追蹤離散低音音符序列寫入 `bass_notes`。
4. **段落能量與鼓組律動**：純讀取快取的 `stem_rms` 與 `drums_onset_kick/snare` 產出 `energy_tier`（0–3）與 `drum_groove`。

### 4.3 Stage 3 約束式多風格編曲層（純 CPU，確定性）
1. **設定驅動多風格規劃**：每個小節依 `(energy_tier, drum_groove, style_yaml)` 選型。風格插件（`ballad.yaml`、`pop_virtuoso.yaml`、`jazz_lounge.yaml`、`classical_nocturne.yaml`）純為織體模板、Voicing 偏好、再和聲規則與律動變形之設定檔。
2. **內建硬約束之 Voicing DP（`voicing_dp.py`）**：
   - 最小化相鄰和弦聲部進行距離，生成候選時直接套用三條硬約束：
     1. 單手同時落鍵跨度優先 `<= 12` 半音、硬上限 `<= 16` 半音；
     2. **雙手嚴格不交叉：`LH_max <= RH_min - 2`**（左手最高音至少低於**右手最低音** 2 個半音，涵蓋右手內聲部三／六度與低八度疊音，徹底堵住撞音漏洞）；
     3. 雙手不同音、無同音重疊。
   - `playability.py`（抽取原專案 `split_hands` 與跨度檢查）作為最終斷言校驗器與極端兜底。
   - 有意為之的華彩、倚音、快速經過音與滾奏和弦由編曲器顯式打上 `ornament` / `roll` 標記。
3. **力度階梯與可配置切分踏板（`expression.py`）**：
   - 三層力度：右手最高聲部主旋律（`68–104`）> 左手低音根音（`52–78`，`< MIDI 52` 硬上限 `<= 82`）> 內聲部伴奏（`42–66`）。
   - **可配置 `CC64` 切分踏板**：直接依 IR 和弦／低音切換點生成，將 `pedal_release_offset_ms`（預設 `0 ms`，即新和弦落鍵當下抬腳避免提前出現 50ms 斷氣空隙）與 `pedal_press_delay_ms`（預設 `60 ms`，可調 `50–100 ms` 確保制音器完成清音後再踩下）抽為 `config.example.json` 參數，經試聽實測微調。

### 4.4 Stage 4 渲染與嚴謹審計（CPU）
- `sfizz_render` 強制靜默 `DEVNULL`＋`--use-eot`＋超時保護 → 音樂廳混響 → `-14 LUFS` / `-1.0 dBTP` → `320 kbps .mp3` 時長校驗。
- **`audit.py`（防注水審計）**：
  - 碎音率與跨度檢查自動排除 `ornament` / `roll` 標記音符；
  - 主旋律覆蓋率**僅計右手最高聲部（Top-Voice）**，並搭配 `features_meta.json` 中的**獨立參考音高追蹤器**計算音高準確率；
  - 輸出 `provenance.effective_output_license_tier`，所有硬指標對應 `tests/test_audit_gate.py` 斷言。

## 5. Colab T4（16 GB VRAM）資源與耗時預算

| 階段 | 執行時機 | 主要裝置 | 預估峰值 VRAM | 預估耗時（4 分鐘歌） | 備註 |
| --- | --- | --- | --- | --- | --- |
| **冷啟動環境安裝** | 首次連線（一次性） | CPU / 網路 | 0 GB | **約 2–3 分鐘** | `pip install` 依賴、下載模型權重、從 Drive 還原 `sfizz_render`、下載／解壓 Salamander V3（714 MB）。 |
| Stage 1：`htdemucs` 分離 | 每首一次（快取） | T4 GPU | ~3.0 GB | 約 15–25 秒 | `htdemucs_ft` 需跑 4 個模型（約 4 倍時間），留作 `--hq-stems` 可選。 |
| Stage 1：`beat_this` + `SOME` + `Basic Pitch (ONNX)` + `BTC` + 特徵提取 | 每首一次（快取） | T4 GPU / CPU | ~2.5 GB | 約 20–35 秒 | 分步載入與 `empty_cache()`，寫入 `features_cache`。 |
| Stage 2–3：理解層＋Voicing DP＋表情 | 每次調整／切風格 | CPU | 0 GB | **約 2–5 秒** | 本地 CPU 針對 Fixture 高速迭代。 |
| Stage 4：`sfizz_render` + `ffmpeg` 320k MP3 | 每次輸出 | CPU | 0 GB | 約 25–45 秒 | 靜默 stderr 輸出＋時長校驗。 |
| **單曲熱啟動總計** | **已安裝環境後** | **T4 GPU** | **峰值 < 4 GB** | **約 1.5–2 分鐘** | 支援 `AUTO_DISCONNECT_GPU = True`。 |

## 6. Antigravity 協作開發流程（Step 0 Spike 先行＋Fixture 驅動）

1. **Step 0A（Colab Python 3.13 環境 Spike + 基準量測）**：先在當前 Colab Python 3.13 環境一次裝齊並跑通 `htdemucs`、`beat_this`、`SOME`、`Basic Pitch (onnxruntime)` 與 `BTC`（單曲端到端無衝突、無 TensorFlow）；同步以新定義（僅右手最高聲部＋獨立參考音高追蹤器）量測基準，鎖定 Phase 1 門檻。
2. **Step 0B（雙 Schema 契約鎖定）**：實作 `src/features_schema.py` 與 `src/manifest.py`（Pydantic v2＋JSON Schema）及 `tests/test_schemas.py`。
3. **Step 1（建立 3–5 首測試曲 Stage 1 特徵快取 Fixture）**：於 Colab T4 產出派生特徵快取（不含原始音檔），存個人 Drive 與本地 `.gitignore`。
4. **Step 2（按層並行高速迭代）**：感知、理解、編曲、渲染／審計四層各以 `features_cache` 與 `manifest.json` 為界並行開發，本地 CPU 數秒一輪跑完「改碼 → 產 MIDI → `pytest` 硬指標門禁」。
5. **Step 3（工程紀律硬鎖死）**：倉庫規則明定四條紅線——（a）程式碼 100% MIT 且不打包任何權重、（b）禁個人路徑與受版權音檔、（c）禁曲目硬編碼、（d）每次改動必過 `pytest` 審計門禁。
