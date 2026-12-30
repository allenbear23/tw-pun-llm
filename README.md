# tw-pun-llm

繁體中文（台灣）諧音梗偵測與生成 AI 模型微調專案。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/allenbear23/tw-pun-llm/blob/main/train_pun_llm.ipynb)

## 任務範圍

1. **諧音梗偵測**：輸入句子，輸出結構化 JSON（`is_pun`、`pun_phrase`、`original_phrase`、`phonetic_match`、`explanation`）。
2. **諧音梗生成**：依主題先輸出讀音拆解與同音／近音替換詞，再生成笑話。
3. **語音涵蓋**：國語同音／近音（含台灣口語平翹舌、前後鼻音、f/h 混淆）、台語諧音、中英混用諧音（不含純英文諧音梗）。

## 專案結構

```text
tw-pun-llm/
├── data/
│   ├── pun_dataset.jsonl         # 總資料集（3,393 筆）
│   ├── pun_dataset_add500.jsonl  # v2 補缺增量包（500 筆）
│   ├── train.jsonl               # 訓練集（3,053 筆，90%）
│   └── val.jsonl                 # 驗證集（340 筆，10%）
├── scripts/
│   └── audit_dataset.py    # 資料集體檢腳本
├── pun_detector.py         # pypinyin 台灣模糊音檢索與滑動視窗偵測工具
├── train_pun_llm.ipynb     # Google Colab T4 GPU Unsloth QLoRA 一鍵微調 Notebook
└── requirements.txt
```

## 資料集概況

| 類別 | 總集（3,393） | Train（3,053） | Val（340） |
|---|---:|---:|---:|
| `detect_pos` | 1,257（37.0%） | 1,138（37.3%） | 119（35.0%） |
| `detect_neg` | 1,050（30.9%） | 956（31.3%） | 94（27.6%） |
| `generate` | 1,086（32.0%） | 959（31.4%） | 127（37.4%） |

## 快速開始

### 1. Google Colab 開始訓練

點擊上方 **Open In Colab** 開啟 `train_pun_llm.ipynb`，將執行階段切換為 **T4 GPU** 後依序執行即可：

- 基底模型：`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
- LoRA 參數：`r=16`, `lora_alpha=16`, `num_train_epochs=3`, `learning_rate=2e-4`
- 訓練過程自動 `git clone` 本 repo 載入 `data/train.jsonl` 與 `data/val.jsonl`，並於訓練後計算驗證集 JSON 合法率與偵測 F1。

### 2. 資料集體檢

```bash
python3 scripts/audit_dataset.py
```

### 3. 本地發音檢索工具測試

```bash
pip install -r requirements.txt
python3 pun_detector.py
```
